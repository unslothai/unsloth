# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Must stay torch-free."""

import json
import os
import re
import tempfile
from typing import Any, Optional

# Some rows never produce a step (eval split, train_on_responses_only).
MAX_STEPS_ROW_SLACK = 4
MIN_MAX_STEPS_ROWS = 1024
WORLD_SIZE_ENV_VARS = (
    "WORLD_SIZE",
    "LOCAL_WORLD_SIZE",
    "MLX_WORLD_SIZE",
    "OMPI_COMM_WORLD_SIZE",
    "PMI_SIZE",
    "PMIX_SIZE",
    "MPI_WORLD_SIZE",
    "MV2_COMM_WORLD_SIZE",
)
# mlx.launch ring and JACCL export a path to a JSON list, one entry per rank.
WORLD_SIZE_ENV_FILES = (
    "MLX_HOSTFILE",
    "MLX_IBV_DEVICES",
)
MAX_WORLD_SIZE_FILE_BYTES = 1 << 20
# Its absence is the signal that a checkpoint predates the bound.
ROW_BOUND_MARKER_FILE = "unsloth_row_bound.json"
_CHECKPOINT_DIR_RE = re.compile(r"^checkpoint-\d+$")


def _int_or(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _positive_int(value: Any, default: int) -> int:
    number = _int_or(value, default)
    return number if number > 0 else default


def _seed_int(value: Any, default: int) -> int:
    number = _int_or(value, default)
    return number if number >= 0 else default


def world_size_from_rank_files(environ: Any = None) -> int:
    """Reads only regular files: a fifo could hang."""
    source = os.environ if environ is None else environ
    sizes = [1]
    for name in WORLD_SIZE_ENV_FILES:
        try:
            value = source.get(name)
            if not value:
                continue
            if value.lstrip()[:1] in ("[", "{"):
                payload = json.loads(value[:MAX_WORLD_SIZE_FILE_BYTES])
            elif os.path.isfile(value):
                with open(value, "rb") as handle:
                    payload = json.loads(handle.read(MAX_WORLD_SIZE_FILE_BYTES))
            else:
                continue
        except (OSError, UnicodeError, ValueError, TypeError, AttributeError):
            continue
        if isinstance(payload, dict):
            payload = payload.get("hosts")
        if isinstance(payload, list):
            sizes.append(len(payload))
    return max(sizes)


def world_size_from_env(environ: Any = None) -> int:
    source = os.environ if environ is None else environ
    numbers = max(_positive_int(source.get(name), 1) for name in WORLD_SIZE_ENV_VARS)
    return max(numbers, world_size_from_rank_files(source))


def world_size_env_report(environ: Any = None) -> str:
    source = os.environ if environ is None else environ
    parts = []
    for name in WORLD_SIZE_ENV_VARS + WORLD_SIZE_ENV_FILES:
        try:
            value = source.get(name)
        except Exception:  # noqa: BLE001 - a log line must not be what fails a run
            continue
        if value:
            parts.append(f"{name}={str(value)[:64]}")
    return ", ".join(parts) or "no launcher variable set"


def max_steps_dataset_rows(
    max_steps: Any,
    batch_size: Any,
    gradient_accumulation_steps: Any,
    *,
    world_size: Any = None,
) -> Optional[int]:
    steps = _positive_int(max_steps, 0)
    if steps <= 0:
        return None
    replicas = _positive_int(world_size, 0) or world_size_from_env()
    per_step = _positive_int(batch_size, 1) * _positive_int(gradient_accumulation_steps, 1)
    return max(MIN_MAX_STEPS_ROWS, steps * per_step * replicas * MAX_STEPS_ROW_SLACK)


def effective_packing(config: dict, branch_never_packs: bool = False) -> bool:
    """Pass the model probe's branch, not the client dataset flags."""
    if not config.get("packing", False):
        return False
    return not branch_never_packs


def max_train_rows_for_config(
    config: dict,
    branch_never_packs: bool = False,
    *,
    world_size: Any = None,
) -> Optional[int]:
    """world_size is not read from the config: it could be stale."""
    if effective_packing(config, branch_never_packs = branch_never_packs):
        return None
    return max_steps_dataset_rows(
        config.get("max_steps", 0) or 0,
        config.get("batch_size", 2),
        config.get("gradient_accumulation_steps", 4),
        world_size = world_size,
    )


def run_dir_for_checkpoint(checkpoint_path: Any) -> Optional[str]:
    if not checkpoint_path:
        return None
    path = str(checkpoint_path).rstrip("/\\")
    if not path:
        return None
    head, tail = os.path.split(path)
    if _CHECKPOINT_DIR_RE.match(tail):
        return head or os.curdir
    return path


def record_row_bound(
    output_dir: Any,
    max_train_rows: Optional[int],
    seed: Any = 3407,
    reads_grades: bool = True,
) -> bool:
    run_dir = run_dir_for_checkpoint(output_dir)
    if not run_dir:
        return False
    marker = os.path.join(run_dir, ROW_BOUND_MARKER_FILE)
    tmp_path = None
    try:
        payload = json.dumps(
            {
                "max_train_rows": _positive_int(max_train_rows, 0) or None,
                "seed": _seed_int(seed, 3407),
                "reads_grades": reads_grades,
            }
        )
        handle, tmp_path = tempfile.mkstemp(dir = run_dir, prefix = ".row_bound_", suffix = ".tmp")
        with os.fdopen(handle, "w", encoding = "utf-8") as tmp_file:
            tmp_file.write(payload)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, marker)
        tmp_path = None
    except (OSError, UnicodeError, TypeError, ValueError):
        return False
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return True


def row_bound_for_resume(
    checkpoint_path: Any,
    max_train_rows: Optional[int],
    seed: Any = 3407,
) -> tuple[Optional[int], int]:
    """Resume reuses the marked run's rows and seed; no readable marker means no bound."""
    fallback_seed = _seed_int(seed, 3407)
    if not checkpoint_path:
        return max_train_rows, fallback_seed
    run_dir = run_dir_for_checkpoint(checkpoint_path)
    if not run_dir:
        return max_train_rows, fallback_seed
    try:
        with open(os.path.join(run_dir, ROW_BOUND_MARKER_FILE), encoding = "utf-8") as handle:
            marker = json.load(handle)
        recorded = marker["max_train_rows"]
    except (OSError, UnicodeDecodeError, ValueError, TypeError, KeyError):
        return None, fallback_seed
    return _positive_int(recorded, 0) or None, _seed_int(marker.get("seed"), fallback_seed)


def resumes_ungraded_run(checkpoint_path: Any) -> bool:
    """Whether the run to resume started before rows marked as wrong answers were left out of training."""
    run_dir = run_dir_for_checkpoint(checkpoint_path)
    if not run_dir:
        return False
    try:
        with open(os.path.join(run_dir, ROW_BOUND_MARKER_FILE), encoding = "utf-8") as handle:
            return json.load(handle).get("reads_grades") is not True
    except (OSError, ValueError, AttributeError):
        return True


def bound_dataset_rows(
    dataset,
    max_train_rows: Optional[int],
    seed: Any = 3407,
    *,
    on_bound = None,
):
    """Shuffled, because an ordered corpus's head is one slab; apply before formatting."""
    if not max_train_rows or max_train_rows <= 0:
        return dataset
    # DatasetDict len() is its split count, so guard on ops.
    if not hasattr(dataset, "shuffle") or not hasattr(dataset, "select"):
        return dataset
    try:
        total_rows = len(dataset)
    except TypeError:
        return dataset
    if total_rows <= max_train_rows:
        return dataset
    bounded = dataset.shuffle(seed = _seed_int(seed, 3407)).select(range(max_train_rows))
    if on_bound is not None:
        on_bound(max_train_rows, total_rows)
    return bounded


def slice_dataset_rows(dataset, start: Optional[int], end: Optional[int]):
    total = len(dataset)
    start = max(0, start or 0)
    if start >= total:
        raise ValueError(
            f"Train Split Start {start} is past the last row of this dataset ({total} rows)."
        )
    end = max(start, min(total - 1 if end is None else end, total - 1))
    return dataset.select(range(start, end + 1)), start, end
