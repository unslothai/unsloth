# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""boto3 is optional and installed on first S3 load; credentials must never be logged or persisted."""

from __future__ import annotations

from core.training.account_jobs import (
    account_path,
    managed_account,
    require_explicit_credentials,
)
from utils.paths import ensure_dir, tmp_root
import csv
import json
import logging
import os
import shutil
import tempfile
import unicodedata
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from importlib.util import find_spec
from typing import Callable, Optional
from utils.datasets.format_detection import _AUDIO_EXTENSIONS
from utils.paths.path_utils import drop_shadowed_appledouble_names
from utils.s3_runtime import ensure_boto3

logger = logging.getLogger(__name__)

# Extensions the local-file loader (UnslothTrainer._loader_for_files) understands.
SUPPORTED_EXTENSIONS = (".parquet", ".json", ".jsonl", ".csv")
_JSON_EXTENSIONS = (".json", ".jsonl")
_IGNORED_METADATA_FILENAMES = {
    "dataset_info.json",
    "metadata.json",
    "schema.json",
    "state.json",
}
_REWRITABLE_MANIFEST_EXTENSIONS = (".json", ".jsonl", ".csv", ".parquet")
_HELD_OUT_SPLIT_DIRS = {"test", "validation", "valid", "val", "eval", "dev"}
# Must stay below botocore's default pool of 10 connections per client.
_AUDIO_DOWNLOAD_WORKERS = 8


class S3DownloadCancelled(RuntimeError):
    """Raised when the caller cancels an S3 dataset download."""


class S3DatasetDownload:
    def __init__(
        self,
        files: list[str],
        temp_dir: Optional[str] = None,
        audio_paths: frozenset[str] = frozenset(),
    ):
        self.files = files
        self.temp_dir = temp_dir
        self.audio_paths = audio_paths

    def cleanup(self) -> None:
        if not self.temp_dir:
            return
        shutil.rmtree(self.temp_dir, ignore_errors = True)
        self.temp_dir = None


def boto3_available() -> bool:
    return find_spec("boto3") is not None


def _build_s3_client(s3_config: dict):
    """Explicit keys win; otherwise the default credential chain (IAM role, env, shared files)."""
    require_explicit_credentials({"s3_dataset": s3_config})
    import boto3

    region = s3_config.get("region") or "us-east-1"
    use_iam_role = bool(s3_config.get("use_iam_role"))
    access_key_id = s3_config.get("access_key_id")
    secret_access_key = s3_config.get("secret_access_key")

    if not use_iam_role and access_key_id and secret_access_key:
        return boto3.client(
            "s3",
            region_name = region,
            aws_access_key_id = access_key_id,
            aws_secret_access_key = secret_access_key,
        )
    return boto3.client("s3", region_name = region)


def _list_dataset_keys(client, bucket: str, prefix: Optional[str]) -> list[str]:
    paginator = client.get_paginator("list_objects_v2")
    list_kwargs = {"Bucket": bucket}
    if prefix:
        list_kwargs["Prefix"] = prefix

    keys: list[str] = []
    for page in paginator.paginate(**list_kwargs):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.endswith("/"):
                continue
            if os.path.basename(key).lower() in _IGNORED_METADATA_FILENAMES:
                continue
            if key.lower().endswith(SUPPORTED_EXTENSIONS + _AUDIO_EXTENSIONS):
                keys.append(key)
    # Drop an AppleDouble key only when the object it describes is in the same listing.
    return drop_shadowed_appledouble_names(keys)


def _is_audio_key(key: str) -> bool:
    return key.lower().endswith(_AUDIO_EXTENSIONS)


def _extension_family(key: str) -> str:
    ext = os.path.splitext(key)[1].lower()
    if ext in _JSON_EXTENSIONS:
        return "json"
    return ext.lstrip(".")


def _validate_single_extension_family(keys: list[str]) -> None:
    families: list[str] = []
    for key in keys:
        family = _extension_family(key)
        if family not in families:
            families.append(family)

    if len(families) <= 1:
        return

    raise ValueError(
        "S3 prefix contains mixed dataset formats "
        f"({', '.join(families)}). Keep one dataset format under the selected prefix."
    )


def _contained_local_path(
    target_dir: str,
    parts: list[str],
    pathmod = os.path,
) -> str:
    """Refuse absolute, drive or escaping keys, which Windows path joins honour."""
    if any(pathmod.isabs(part) or pathmod.splitdrive(part)[0] for part in parts):
        raise ValueError(
            "S3 key is an absolute path and cannot be downloaded into the dataset directory."
        )
    # Win32 trims trailing dots and spaces, so ".. " can act as "..".
    if any(
        seg.rstrip(" .") == ""
        for part in parts
        for seg in part.replace("\\", "/").split("/")
        if seg
    ):
        raise ValueError("S3 key has a dot-only path segment and cannot be downloaded.")
    root = pathmod.normcase(pathmod.normpath(pathmod.abspath(target_dir)))
    resolved = pathmod.normcase(pathmod.normpath(pathmod.join(root, *parts)))
    if resolved == root or not resolved.startswith(pathmod.join(root, "")):
        raise ValueError("S3 key resolves outside the dataset directory and cannot be downloaded.")
    return pathmod.join(target_dir, *parts)


def _local_path_key(path: str) -> str:
    return unicodedata.normalize("NFC", os.path.normpath(path)).casefold()


def _unique_local_path(target_dir: str, filename: str, used_paths: set[str]) -> str:
    stem, ext = os.path.splitext(filename)
    candidate = _contained_local_path(target_dir, [filename])
    suffix = 1
    while _local_path_key(candidate) in used_paths or os.path.exists(candidate):
        candidate = _contained_local_path(target_dir, [f"{stem}_{suffix}{ext}"])
        suffix += 1
    used_paths.add(_local_path_key(candidate))
    return candidate


def _raise_if_cancelled(cancel_callback: Optional[Callable[[], bool]]) -> None:
    if cancel_callback is not None and cancel_callback():
        raise S3DownloadCancelled("S3 dataset download cancelled")


def _download_one(
    client,
    bucket,
    key,
    local_path,
    cancel_callback,
    transfer_config = None,
) -> None:
    download_kwargs = {}
    if transfer_config is not None:
        download_kwargs["Config"] = transfer_config
    if cancel_callback is not None:
        download_kwargs["Callback"] = lambda _bytes: _raise_if_cancelled(cancel_callback)
    client.download_file(bucket, key, local_path, **download_kwargs)
    _raise_if_cancelled(cancel_callback)


def _key_relative_to_prefix(key: str, prefix: Optional[str]) -> str:
    if prefix and key.startswith(prefix):
        key = key[len(prefix) :]
    return key.lstrip("/")


def _keep_train_split(
    keys: list[str], audio_keys: list[str], prefix: Optional[str], where: str
) -> tuple[list[str], list[str]]:
    root = prefix or ""
    if root and not root.endswith("/"):
        root += "/"

    def folder(key):
        if not key.startswith(root):
            return None
        return key[len(root) :].partition("/")[0].lower()

    # A single manifest can reference clips in both train/ and test/.
    splits = (_HELD_OUT_SPLIT_DIRS | {"train"}).intersection(map(folder, keys))
    held_out = sorted(splits - {"train"})
    if not held_out or ("train" not in splits and len(held_out) == 1):
        return keys, []
    if "train" not in splits:
        raise ValueError(
            f"{where} holds the splits {', '.join(held_out)} and no train/ folder. "
            "Point the prefix at the one split to train on."
        )
    logger.info(
        "S3 prefix %s has split folders; training on train/ only, skipping %s", where, held_out
    )
    return (
        [key for key in keys if folder(key) in (None, "train")],
        [key for key in audio_keys if folder(key) in held_out],
    )


def _structured_local_paths(
    prefix: Optional[str], keys: list[str], target_dir: str
) -> dict[str, str]:
    local_by_key: dict[str, str] = {}
    used_paths: set[str] = set()
    for key in keys:
        relative = _key_relative_to_prefix(key, prefix)
        parts = [part for part in relative.split("/") if part not in ("", ".")]
        # ".." is a legal S3 key segment: refuse rather than write above target_dir.
        if ".." in parts or not parts:
            raise ValueError(
                f"S3 key {key!r} contains '..' or empty path segments and cannot "
                "be downloaded into the dataset directory."
            )
        path = _contained_local_path(target_dir, parts)
        local_by_key[key] = _unique_local_path(
            os.path.dirname(path), os.path.basename(path), used_paths
        )
    return local_by_key


def _download_structured(
    client,
    bucket: str,
    local_by_key: dict[str, str],
    cancel_callback,
    max_workers: int = 1,
):
    if max_workers <= 1 or len(local_by_key) <= 1:
        for key, local_path in local_by_key.items():
            _raise_if_cancelled(cancel_callback)
            os.makedirs(os.path.dirname(local_path), exist_ok = True)
            _download_one(client, bucket, key, local_path, cancel_callback)
        return
    workers = min(max_workers, len(local_by_key))
    # CRT ignores use_threads, which bounds ranged GETs to one per worker.
    try:
        from boto3.s3.transfer import TransferConfig
        transfer_config = TransferConfig(use_threads = False, preferred_transfer_client = "classic")
    except ImportError:
        transfer_config = None
    items = enumerate(local_by_key.items())
    errors: list[tuple[int, Exception]] = []
    in_flight: dict = {}
    with ThreadPoolExecutor(max_workers = workers) as pool:
        while True:
            while not errors and len(in_flight) < workers:
                item = next(items, None)
                if item is None:
                    break
                position, (key, local_path) = item
                try:
                    _raise_if_cancelled(cancel_callback)
                    os.makedirs(os.path.dirname(local_path), exist_ok = True)
                except Exception as exc:
                    errors.append((position, exc))
                    break
                future = pool.submit(
                    _download_one, client, bucket, key, local_path, cancel_callback, transfer_config
                )
                in_flight[future] = position
            if not in_flight:
                break
            done, _ = wait(in_flight, return_when = FIRST_COMPLETED)
            for future in done:
                position = in_flight.pop(future)
                error = future.exception()
                if error is not None:
                    errors.append((position, error))
    if errors:
        raise min(errors, key = lambda error: error[0])[1]


def _rewrite_audio_references(
    manifest_local_by_key: dict[str, str],
    audio_local_by_key: dict[str, str],
    bucket: str,
    prefix: Optional[str],
    unused_paths: Optional[dict[str, str]] = None,
) -> None:
    """Rewrite audio values naming a key to local paths; refuse one whose prefix and manifest readings differ."""
    lookup: dict[str, str] = {}
    for key, local_path in audio_local_by_key.items():
        lookup[_key_relative_to_prefix(key, prefix)] = local_path
        lookup[f"s3://{bucket}/{key}"] = local_path

    for manifest_key, manifest_path in manifest_local_by_key.items():
        if not manifest_path.lower().endswith(_REWRITABLE_MANIFEST_EXTENSIONS):
            continue
        manifest_dir = os.path.dirname(_key_relative_to_prefix(manifest_key, prefix))

        def resolve(value):
            if not isinstance(value, str) or not value.lower().endswith(_AUDIO_EXTENSIONS):
                return None
            direct = lookup.get(value)
            relative_to_manifest = os.path.normpath(os.path.join(manifest_dir, value))
            relative = lookup.get(relative_to_manifest.replace(os.sep, "/"))
            if direct is not None and relative is not None and direct != relative:
                raise ValueError(
                    f"Ambiguous audio reference {value!r} in S3 manifest {manifest_key!r}: "
                    "it matches different prefix-relative and manifest-relative files. "
                    "Use './' for a manifest-relative path or a full 's3://' URI."
                )
            path = direct if direct is not None else relative
            if path is not None and unused_paths:
                unused_paths.pop(path, None)
            return path

        if manifest_path.lower().endswith(".csv"):
            _rewrite_csv_manifest(manifest_path, resolve)
        elif manifest_path.lower().endswith(".parquet"):
            _rewrite_parquet_manifest(manifest_path, resolve)
        else:
            _rewrite_json_manifest(manifest_path, resolve)


def _rewrite_row(row, resolve) -> None:
    if not isinstance(row, dict):
        return
    for column, value in row.items():
        row[column] = _rewritten(value, resolve)


def _rewritten(value, resolve):
    replacement = resolve(value)
    if replacement is not None:
        return replacement
    if isinstance(value, dict):
        # HF undecoded audio: {"path": ..., "bytes": ...}
        replacement = resolve(value.get("path"))
        if replacement is not None:
            value["path"] = replacement
    elif isinstance(value, list):
        return [_rewritten(item, resolve) for item in value]
    return value


def _rewrite_json_manifest(manifest_path: str, resolve) -> None:
    # utf-8-sig: a manifest written with a BOM is still one of ours to rewrite.
    with open(manifest_path, encoding = "utf-8-sig") as f:
        text = f.read()
    try:
        data = None if manifest_path.lower().endswith(".jsonl") else json.loads(text)
    except json.JSONDecodeError:
        data = None  # JSON Lines in a .json file
    if data is None:
        # Text mode normalizes CRLF; Unicode separators inside strings are data.
        rows = [json.loads(line) for line in text.split("\n") if line.strip()]
        for row in rows:
            _rewrite_row(row, resolve)
        with open(manifest_path, "w", encoding = "utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii = False) + "\n")
        return
    # A single JSON Lines record also parses as a complete JSON object, so keep its object shape.
    if not isinstance(data, (dict, list)):
        return
    for row in [data] if isinstance(data, dict) else data:
        _rewrite_row(row, resolve)
    with open(manifest_path, "w", encoding = "utf-8") as f:
        json.dump(data, f, ensure_ascii = False)


def _rewrite_csv_manifest(manifest_path: str, resolve) -> None:
    with open(manifest_path, encoding = "utf-8-sig", newline = "") as f:
        rows = list(csv.reader(f))
    changed = False
    for row in rows:
        for index, cell in enumerate(row):
            replacement = resolve(cell)
            if replacement is not None:
                row[index] = replacement
                changed = True
    if not changed:
        return
    with open(manifest_path, "w", encoding = "utf-8", newline = "") as f:
        csv.writer(f).writerows(rows)


def _rewrite_parquet_manifest(manifest_path: str, resolve) -> None:
    """Keep the Arrow/HF schema and bound memory to one batch; replace only a completed rewrite."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    changed = False

    def replacement(value):
        nonlocal changed
        result = resolve(value)
        if result is not None and result != value:
            changed = True
        return result

    def rewrite_strings(column):
        dtype = column.type.value_type if pa.types.is_dictionary(column.type) else column.type
        if not (
            pa.types.is_string(dtype)
            or pa.types.is_large_string(dtype)
            or pa.types.is_string_view(dtype)
        ):
            return column
        values = column.to_pylist()
        updated = []
        for value in values:
            path = replacement(value)
            updated.append(value if path is None else path)
        return column if updated == values else pa.array(updated, type = column.type)

    def rewrite(column):
        # Non-path arrays stay in Arrow: Python cannot represent every timestamp or nanosecond time.
        dtype = column.type
        if pa.types.is_struct(dtype):
            index = dtype.get_field_index("path")
            if index < 0:
                return column
            path = column.flatten()[index]
            updated = rewrite_strings(path)
            if updated is path:
                return column
            return pa.StructArray.from_arrays(
                [updated if i == index else column.field(i) for i in range(dtype.num_fields)],
                type = dtype,
                mask = column.is_null(),
            )
        if pa.types.is_list(dtype) or pa.types.is_large_list(dtype):
            offsets = column.offsets
            start = offsets[0].as_py()
            values = column.values.slice(start, offsets[-1].as_py() - start)
            updated = rewrite(values)
            if updated is values:
                return column
            offsets = pc.subtract(offsets, pa.scalar(start, type = offsets.type))
            return type(column).from_arrays(offsets, updated, type = dtype, mask = column.is_null())
        if pa.types.is_fixed_size_list(dtype):
            values = column.values.slice(
                column.offset * dtype.list_size, len(column) * dtype.list_size
            )
            updated = rewrite(values)
            if updated is values:
                return column
            return pa.FixedSizeListArray.from_arrays(updated, type = dtype, mask = column.is_null())
        return rewrite_strings(column)

    fd, staged = tempfile.mkstemp(
        prefix = ".unsloth_s3_", suffix = ".parquet", dir = os.path.dirname(manifest_path)
    )
    os.close(fd)
    try:
        with pq.ParquetFile(manifest_path) as source:
            schema = source.schema_arrow
            with pq.ParquetWriter(staged, schema) as writer:
                for batch in source.iter_batches(batch_size = 1024):
                    writer.write_table(
                        pa.Table.from_arrays(
                            [rewrite(column) for column in batch.columns], schema = schema
                        )
                    )
        if changed:
            os.replace(staged, manifest_path)
    finally:
        try:
            os.unlink(staged)
        except FileNotFoundError:
            pass


def prepare_s3_dataset_download(
    s3_config: dict,
    dest_dir: Optional[str] = None,
    cancel_callback: Optional[Callable[[], bool]] = None,
) -> S3DatasetDownload:
    """Call ``cleanup()`` on the result after the dataset loader has materialized the data."""
    bucket = s3_config.get("bucket")
    if not bucket:
        raise ValueError("s3_config.bucket is required")
    prefix = s3_config.get("prefix")

    _raise_if_cancelled(cancel_callback)
    if not boto3_available():
        ensure_boto3()
    client = _build_s3_client(s3_config)

    keys, audio_keys = [], []
    for key in _list_dataset_keys(client, bucket, prefix):
        (audio_keys if _is_audio_key(key) else keys).append(key)
    _raise_if_cancelled(cancel_callback)
    where = f"s3://{bucket}/{prefix}" if prefix else f"s3://{bucket}"
    keys, held_out_audio = _keep_train_split(keys, audio_keys, prefix, where)
    if not keys:
        if audio_keys:
            raise ValueError(
                f"Found {len(audio_keys)} audio file(s) under {where} but no manifest. "
                "An audio dataset needs a JSON/JSONL/CSV/Parquet manifest beside the audio, "
                "with a column of audio paths and a column of transcriptions."
            )
        raise ValueError(
            f"No supported dataset files ({', '.join(SUPPORTED_EXTENSIONS)}) "
            f"found under {where}"
        )

    _validate_single_extension_family(keys)

    owns_temp_dir = dest_dir is None
    account_path(dest_dir)
    target_dir = dest_dir or tempfile.mkdtemp(
        prefix = "unsloth_s3_dataset_",
        **({"dir": str(ensure_dir(tmp_root()))} if managed_account() else {}),
    )
    try:
        os.makedirs(target_dir, exist_ok = True)
        if owns_temp_dir:
            from core.export.reap import _register_staging
            _register_staging(target_dir)

        local_files: list[str] = []
        audio_local_by_key: dict[str, str] = {}
        if audio_keys:
            local_by_key = _structured_local_paths(prefix, keys + audio_keys, target_dir)
            manifest_local_by_key = {key: local_by_key[key] for key in keys}
            audio_local_by_key = {key: local_by_key[key] for key in audio_keys}
            _download_structured(client, bucket, manifest_local_by_key, cancel_callback)
            # Rewrite before the audio download so a bad manifest fails without fetching it.
            unused_paths = {local_by_key[key]: key for key in held_out_audio}
            _rewrite_audio_references(
                manifest_local_by_key, audio_local_by_key, bucket, prefix, unused_paths
            )
            for key in unused_paths.values():
                del audio_local_by_key[key]
            _download_structured(
                client, bucket, audio_local_by_key, cancel_callback, _AUDIO_DOWNLOAD_WORKERS
            )
            local_files = list(manifest_local_by_key.values())
        else:
            used_paths: set[str] = set()
            for key in keys:
                _raise_if_cancelled(cancel_callback)
                filename = os.path.basename(key)
                local_path = _unique_local_path(target_dir, filename, used_paths)
                _download_one(client, bucket, key, local_path, cancel_callback)
                local_files.append(local_path)
    except Exception:
        if owns_temp_dir:
            shutil.rmtree(target_dir, ignore_errors = True)
        raise

    logger.info(
        "Downloaded %d dataset file(s) from s3://%s/%s to %s",
        len(local_files),
        bucket,
        prefix or "",
        target_dir,
    )
    return S3DatasetDownload(
        files = local_files,
        temp_dir = target_dir if owns_temp_dir else None,
        audio_paths = frozenset(audio_local_by_key.values()),
    )


def download_s3_dataset(
    s3_config: dict,
    dest_dir: Optional[str] = None,
    cancel_callback: Optional[Callable[[], bool]] = None,
) -> list[str]:
    download = prepare_s3_dataset_download(
        s3_config,
        dest_dir = dest_dir,
        cancel_callback = cancel_callback,
    )
    return download.files
