# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import structlog
import loggers
import logging
import re
import shutil
import time
import traceback
import unicodedata
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

# Before data-designer imports mcp.
from utils.mcp_without_pywin32 import let_mcp_run_without_pywin32

let_mcp_run_without_pywin32()

from ..jsonable import to_jsonable, to_preview_jsonable_row
from ..local_callable_validators import oxc_validator_session
from .constants import EVENT_JOB_COMPLETED, EVENT_JOB_ERROR, EVENT_JOB_STARTED
from ..service import (
    build_config_builder,
    create_data_designer,
    _unify_cell_types,
    install_public_egress_guard,
    write_parquet_with_unified_types,
)
from utils.paths.lazy import LazyPath
from utils.paths import ensure_dir, recipe_datasets_root
from utils.code_integrity import refused_library_message
from utils.log_redaction import redact_log_text

# Fresh spawned interpreter: re-apply main.py's process-wide network injections.
from utils.native_tls import activate_native_tls
from utils.happy_eyeballs import activate_happy_eyeballs
from utils.paths.path_utils import drop_appledouble_metadata

activate_native_tls()
activate_happy_eyeballs()

_ARTIFACT_ROOT = LazyPath(recipe_datasets_root)
_RE_GITHUB_CURSOR = re.compile(r"\bcursor=[^\s,]+")


def _sanitize_log_message(message: str) -> str:
    return redact_log_text(_RE_GITHUB_CURSOR.sub("cursor=<redacted>", message))


class _QueueLogHandler(logging.Handler):
    def __init__(self, event_queue):
        super().__init__()
        self._q = event_queue

    def emit(self, record: logging.LogRecord) -> None:
        try:
            event = {
                "type": "log",
                "ts": record.created,
                "level": record.levelname,
                "logger": record.name,
                "message": _sanitize_log_message(record.getMessage()),
            }
            self._q.put(event)
        except (OSError, RuntimeError, ValueError):
            pass


def _slugify_run_name(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    ascii_only = normalized.encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", ascii_only).strip("-").lower()
    if not slug:
        return ""
    return slug[:80].strip("-")


def _build_dataset_name(*, run_name: str | None, job_id: str, artifact_root: Path) -> str:
    fallback = f"recipe_{job_id}"
    slug = _slugify_run_name(run_name or "")
    base_name = f"recipe_{slug}" if slug else fallback
    candidate = base_name
    suffix = 2
    while (artifact_root / candidate).exists():
        candidate = f"{base_name}_{suffix}"
        suffix += 1
    return candidate


def run_job_process(*, event_queue, recipe: dict[str, Any], run: dict[str, Any]) -> None:
    """Subprocess entrypoint. Sends events to `event_queue`."""
    import os

    # Read once at data_designer import; else each preview/batch blocks on a telemetry POST.
    os.environ.setdefault("NEMO_TELEMETRY_ENABLED", "false")

    from utils.security.dataset_media import install as guard_dataset_media
    from utils.security.fsspec_reference import install as guard_fsspec_references
    from utils.security.parquet_brotli import install as guard_brotli_parquet
    from core.data_recipe import token_meter

    install_public_egress_guard()
    guard_dataset_media()
    guard_fsspec_references()
    guard_brotli_parquet()
    os.environ["PYTHONWARNINGS"] = "ignore"

    import warnings
    from loggers.config import LogConfig

    if os.getenv("ENVIRONMENT_TYPE", "production") == "production":
        warnings.filterwarnings("ignore")

    LogConfig.setup_logging(
        service_name = "unsloth-studio-data-worker",
        env = os.getenv("ENVIRONMENT_TYPE", "production"),
    )

    try:
        rows = int(run.get("rows") or 1000)
        job_id = str(run.get("_job_id") or "").strip()
        if not job_id:
            job_id = f"{int(time.time())}"
        run_name_raw = run.get("run_name")
        run_name = run_name_raw if isinstance(run_name_raw, str) else None
        dataset_name = _build_dataset_name(
            run_name = run_name,
            job_id = job_id,
            artifact_root = _ARTIFACT_ROOT,
        )
        merge_batches = bool(run.get("merge_batches"))
        ensure_dir(_ARTIFACT_ROOT)
        run_config_raw = run.get("run_config") or {}
        execution_type = str(run.get("execution_type") or "full").strip().lower()
        planned_artifact_path = (
            str(_ARTIFACT_ROOT / dataset_name) if execution_type != "preview" else None
        )
        event_queue.put(
            {
                "type": EVENT_JOB_STARTED,
                "ts": time.time(),
                "artifact_path": planned_artifact_path,
                "execution_type": execution_type,
            }
        )

        from data_designer.config.run_config import RunConfig

        token_meter.install()

        builder = build_config_builder(recipe)
        designer = create_data_designer(recipe, artifact_path = str(_ARTIFACT_ROOT))

        # DataDesigner resets root logging; attach to the named loggers.
        handler = _QueueLogHandler(event_queue)
        handler.setLevel(logging.INFO)
        for logger_name in (
            "data_designer",
            "scraper",
            "gh_client",
            "data_designer_github_repo_seed",
        ):
            logger = logging.getLogger(logger_name)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
            logger.propagate = True

        if run_config_raw:
            designer.set_run_config(RunConfig.model_validate(run_config_raw))

        if execution_type == "preview":
            with oxc_validator_session():
                results = designer.preview(builder, num_records = rows)
            analysis = (
                None
                if results.analysis is None
                else to_jsonable(results.analysis.model_dump(mode = "json"))
            )
            dataset = (
                []
                if results.dataset is None
                else to_preview_jsonable_row(results.dataset.to_dict(orient = "records"))
            )
            processor_artifacts = (
                None
                if results.processor_artifacts is None
                else to_jsonable(results.processor_artifacts)
            )
            event_queue.put(
                {
                    "type": EVENT_JOB_COMPLETED,
                    "ts": time.time(),
                    "analysis": analysis,
                    "dataset": dataset,
                    "processor_artifacts": processor_artifacts,
                    "artifact_path": None,
                    "error": token_meter.refusal(),
                    "execution_type": execution_type,
                }
            )
        else:
            with oxc_validator_session():
                results = designer.create(builder, num_records = rows, dataset_name = dataset_name)
            analysis = to_jsonable(results.load_analysis().model_dump(mode = "json"))
            _unify_batch_schemas(results.artifact_storage.base_dataset_path)
            if merge_batches:
                _merge_batches_to_single_parquet(results.artifact_storage.base_dataset_path)
            artifact_path = str(results.artifact_storage.base_dataset_path)
            event_queue.put(
                {
                    "type": EVENT_JOB_COMPLETED,
                    "ts": time.time(),
                    "analysis": analysis,
                    "artifact_path": artifact_path,
                    "error": token_meter.refusal(),
                    "execution_type": execution_type,
                }
            )
    except Exception as exc:
        event_queue.put(
            {
                "type": EVENT_JOB_ERROR,
                "ts": time.time(),
                "error": token_meter.refusal()
                or refused_library_message(exc, "Data Recipes")
                or _sanitize_log_message(str(exc)),
                "stack": _sanitize_log_message(traceback.format_exc(limit = 20)),
            }
        )


def _unify_batch_schemas(base_dataset_path: Path) -> None:
    parquet_dir = base_dataset_path / "parquet-files"
    parquet_files = drop_appledouble_metadata(sorted(parquet_dir.glob("*.parquet")))
    if len(parquet_files) <= 1:
        return

    import pyarrow
    import pyarrow.parquet as pyarrow_parquet

    schemas = [pyarrow_parquet.read_schema(path).remove_metadata() for path in parquet_files]
    if all(schema.equals(schemas[0]) for schema in schemas[1:]):
        return

    staged = [path.with_name(path.name + ".unifying") for path in parquet_files]
    try:
        names = list(dict.fromkeys(name for schema in schemas for name in schema.names))
        # Struct vs text needs every row at once, so only those columns are held in memory.
        targets: dict[str, Any] = {}
        rebuilt: dict[str, list[Any]] = {}
        for name in names:
            fields = [schema.field(name) for schema in schemas if name in schema.names]
            if len(fields) == len(schemas) and all(f.type == fields[0].type for f in fields):
                continue
            try:
                targets[name] = (
                    pyarrow.unify_schemas(
                        [pyarrow.schema([field]) for field in fields],
                        promote_options = "permissive",
                    )
                    .field(name)
                    .type
                )
                continue
            except (pyarrow.ArrowInvalid, pyarrow.ArrowTypeError, pyarrow.ArrowNotImplementedError):
                pass
            columns = [
                pyarrow_parquet.read_table(path, columns = [name]).column(name)
                if name in schema.names
                else pyarrow.nulls(pyarrow_parquet.read_metadata(path).num_rows)
                for path, schema in zip(parquet_files, schemas)
            ]
            values = _unify_cell_types([v for column in columns for v in column.to_pylist()])
            merged = pyarrow.array(values, from_pandas = True)
            del values
            rebuilt[name], offset = [], 0
            for column in columns:
                rebuilt[name].append(merged.slice(offset, len(column)))
                offset += len(column)
        for index, (path, target_path) in enumerate(zip(parquet_files, staged)):
            table = pyarrow_parquet.read_table(path)
            for name in names:
                if name in rebuilt:
                    column = rebuilt[name][index]
                elif name in targets:
                    column = (
                        table.column(name)
                        if name in table.column_names
                        else pyarrow.nulls(table.num_rows)
                    ).cast(targets[name])
                else:
                    continue
                if name in table.column_names:
                    table = table.set_column(table.column_names.index(name), name, column)
                else:
                    table = table.append_column(name, column)
            pyarrow_parquet.write_table(
                table.select(names).replace_schema_metadata(None), target_path
            )
    except Exception as exc:
        for path in staged:
            path.unlink(missing_ok = True)
        logging.getLogger("data_designer.unsloth").warning(
            "Batch files kept their own column types: %s", exc
        )
        return
    for path, final in zip(staged, parquet_files):
        path.replace(final)


def _merge_batches_to_single_parquet(base_dataset_path: Path) -> None:
    parquet_dir = base_dataset_path / "parquet-files"
    # Counted, so a companion would make a single-batch job take the merge path and rewrite a dataset that needed none.
    parquet_files = drop_appledouble_metadata(sorted(parquet_dir.glob("*.parquet")))
    if len(parquet_files) <= 1:
        return

    try:
        from data_designer.config.utils.io_helpers import read_parquet_dataset
    except ImportError:
        return

    # Written beside the shards first: a failed write must not take the generated batches with it.
    staged_file = base_dataset_path / "batch_00000.parquet.merging"
    try:
        if not _stream_merge_batches(parquet_dir, parquet_files, staged_file):
            dataframe = read_parquet_dataset(parquet_dir)
            write_parquet_with_unified_types(
                dataframe,
                staged_file,
                lambda frame: frame.to_parquet(staged_file, index = False),
            )
            del dataframe
    except BaseException:
        staged_file.unlink(missing_ok = True)
        raise
    shutil.rmtree(parquet_dir)
    parquet_dir.mkdir(parents = True, exist_ok = True)
    merged_file = parquet_dir / "batch_00000.parquet"
    staged_file.replace(merged_file)
    _rewrite_merged_metadata(
        base_dataset_path = base_dataset_path,
        parquet_file = merged_file,
    )


# Peak memory ~ this buffer + shards in flight, not the whole dataset.
_MERGE_BUFFER_BYTES = 128 * 1024 * 1024
# write_table's default row group cap, as the dataframe path cut them.
_MERGE_ROW_GROUP_ROWS = 1024 * 1024
_MERGE_READ_AHEAD = 4


def _stream_merge_batches(parquet_dir: Path, parquet_files: list[Path], staged_file: Path) -> bool:
    """Write the file the dataframe merge would, shard by shard; False (nothing written) when it could differ."""
    import pandas
    import pyarrow
    import pyarrow.parquet as pyarrow_parquet

    # The folder read skips "."/"_" names and reads everything else, subfolders included; the glob does not.
    if any(path.name.startswith((".", "_")) for path in parquet_files):
        return False
    listed = {path.name for path in parquet_files}
    for entry in parquet_dir.iterdir():
        if entry.name not in listed and not entry.name.startswith((".", "_")):
            return False

    try:
        schemas = [pyarrow_parquet.read_schema(path) for path in parquet_files]
    except Exception:
        # Let the folder read raise its own error naming the file.
        return False
    source_schema = schemas[0]
    for schema in schemas[1:]:
        if schema.names != source_schema.names or schema.types != source_schema.types:
            return False

    # Output schema + pandas metadata: the dataframe path run on zero rows.
    probe = pyarrow.BufferOutputStream()
    pyarrow_parquet.write_table(source_schema.empty_table(), probe)
    frame = pandas.read_parquet(pyarrow.BufferReader(probe.getvalue()), dtype_backend = "pyarrow")
    probe = pyarrow.BufferOutputStream()
    frame.to_parquet(probe, index = False)
    target_schema = pyarrow_parquet.read_schema(pyarrow.BufferReader(probe.getvalue()))
    del frame, probe
    if target_schema.names != source_schema.names or target_schema.types != source_schema.types:
        return False

    pending: list[Any] = []
    pending_rows = pending_bytes = 0
    writing = None
    # Write in the background while the next row group is read.
    with (
        pyarrow_parquet.ParquetWriter(staged_file, target_schema) as writer,
        ThreadPoolExecutor(max_workers = 1) as write_pool,
    ):

        def flush(final: bool) -> None:
            nonlocal pending, pending_rows, pending_bytes, writing
            if not pending:
                return
            table = pyarrow.concat_tables(pending)
            full = table.num_rows - table.num_rows % _MERGE_ROW_GROUP_ROWS
            if final or pending_bytes >= _MERGE_BUFFER_BYTES:
                full = table.num_rows
            if full:
                if writing is not None:
                    writing.result()
                writing = write_pool.submit(
                    writer.write_table, table.slice(0, full), row_group_size = _MERGE_ROW_GROUP_ROWS
                )
            rest = table.slice(full)
            pending = [rest] if rest.num_rows else []
            pending_rows, pending_bytes = rest.num_rows, rest.nbytes if rest.num_rows else 0

        use_threads = len(parquet_files) < _MERGE_READ_AHEAD

        def read(path: Path) -> Any:
            with pyarrow_parquet.ParquetFile(path) as shard:
                return shard.read(use_threads = use_threads)

        with ThreadPoolExecutor(max_workers = _MERGE_READ_AHEAD) as reader:
            upcoming = deque(
                reader.submit(read, path) for path in parquet_files[:_MERGE_READ_AHEAD]
            )
            for path in parquet_files[_MERGE_READ_AHEAD:] + [None] * len(upcoming):
                table = upcoming.popleft().result()
                if path is not None:
                    upcoming.append(reader.submit(read, path))
                table = pyarrow.Table.from_arrays(table.columns, schema = target_schema)
                pending.append(table)
                pending_rows += table.num_rows
                pending_bytes += table.nbytes
                del table
                if pending_rows >= _MERGE_ROW_GROUP_ROWS or pending_bytes >= _MERGE_BUFFER_BYTES:
                    flush(final = False)
        flush(final = True)
        if writing is not None:
            writing.result()
    return True


def _rewrite_merged_metadata(*, base_dataset_path: Path, parquet_file: Path) -> None:
    metadata_path = base_dataset_path / "metadata.json"
    if not metadata_path.exists():
        return

    try:
        metadata = json.loads(metadata_path.read_text(encoding = "utf-8"))
    except (OSError, TypeError, ValueError):
        return

    if not isinstance(metadata, dict):
        return

    relative_parquet_path = str(parquet_file.relative_to(base_dataset_path))
    file_paths = metadata.get("file_paths")
    if not isinstance(file_paths, dict):
        file_paths = {}
    file_paths["parquet-files"] = [relative_parquet_path]
    metadata["file_paths"] = file_paths
    metadata["total_num_batches"] = 1
    metadata["num_completed_batches"] = 1

    try:
        metadata_path.write_text(
            json.dumps(metadata, indent = 2, sort_keys = True),
            encoding = "utf-8",
        )
    except OSError:
        return
