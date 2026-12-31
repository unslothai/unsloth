# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import base64
import binascii
import io
import math
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any


def _pil_to_preview_payload(image: Any) -> dict[str, Any]:
    from core.inference.mcp_images import flattened_rgb

    buffer = io.BytesIO()
    flattened_rgb(image, background = (255, 255, 255)).save(buffer, format = "JPEG", quality = 85)
    return {
        "type": "image",
        "mime": "image/jpeg",
        "width": image.width,
        "height": image.height,
        "data": base64.b64encode(buffer.getvalue()).decode("ascii"),
    }


def _open_pil_image_from_bytes(raw_bytes: bytes):
    from utils.upright import open_upright
    with open_upright(io.BytesIO(raw_bytes)) as image:
        return image.copy()


def _to_pil_from_hf_image_dict(value: Any) -> Any | None:
    if not isinstance(value, dict):
        return None

    raw_bytes = value.get("bytes")
    if isinstance(raw_bytes, (bytes, bytearray)) and len(raw_bytes) > 0:
        try:
            return _open_pil_image_from_bytes(bytes(raw_bytes))
        except (OSError, ValueError):
            pass
    if (
        isinstance(raw_bytes, list)
        and len(raw_bytes) > 0
        and all(isinstance(item, int) and 0 <= item <= 255 for item in raw_bytes)
    ):
        try:
            return _open_pil_image_from_bytes(bytes(raw_bytes))
        except (OSError, ValueError):
            pass

    path_value = value.get("path")
    if isinstance(path_value, str) and path_value.strip():
        # Row cells are user data: a managed account may only preview files it could read itself.
        from fastapi import HTTPException
        from core.training.account_jobs import account_path

        from utils.datasets.remote_images import is_network_share, private_sources_allowed

        # Opening a share path makes Windows sign in to its host (NTLM); the row picked it.
        if is_network_share(path_value) and not private_sources_allowed():
            return None
        try:
            account_path(path_value)
        except (HTTPException, OSError, RuntimeError, ValueError, TypeError):
            return None
        try:
            from utils.upright import open_upright
            with open_upright(Path(path_value)) as image:
                return image.copy()
        except (OSError, ValueError, TypeError):
            return None

    return None


# Resolved once: importing pandas per value cost 30%. Sentinel, since None is a real value.
_NO_SENTINEL = object()
_PANDAS_NA: Any = _NO_SENTINEL
_PANDAS_NAT: Any = _NO_SENTINEL
_PANDAS_SENTINELS_READY = False


def _is_pandas_missing(value: Any) -> bool:
    """Identity check, because pd.isna is element-wise on arrays."""
    global _PANDAS_NA, _PANDAS_NAT, _PANDAS_SENTINELS_READY
    if not _PANDAS_SENTINELS_READY:
        try:
            import pandas as pd  # type: ignore
            _PANDAS_NA, _PANDAS_NAT = pd.NA, pd.NaT
        except ImportError:  # pragma: no cover
            _PANDAS_NA = _PANDAS_NAT = _NO_SENTINEL
        _PANDAS_SENTINELS_READY = True
    return value is _PANDAS_NA or value is _PANDAS_NAT


def to_jsonable(value: Any) -> Any:
    try:
        import numpy as np  # type: ignore
    except ImportError:  # pragma: no cover
        np = None  # type: ignore

    # Must run early: NaT isoformat()s to "NaT" and NA hits the str() fallback.
    if _is_pandas_missing(value):
        return None

    # DuckDB returns a DECIMAL as float and pyarrow as Decimal, so make them match.
    if isinstance(value, Decimal):
        return float(value)

    if np is not None:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            value = value.item()
            if not isinstance(value, float):
                return value

    # pandas' missing number is NaN, and Starlette refuses NaN/inf.
    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(v) for v in value]

    if hasattr(value, "isoformat") and callable(value.isoformat):
        try:
            return value.isoformat()
        except (TypeError, ValueError):
            return value

    return value


def _to_preview_image_payload(value: Any) -> dict[str, Any] | None:
    try:
        from PIL.Image import Image as PILImage  # type: ignore
    except ImportError:  # pragma: no cover
        return None

    if not isinstance(value, PILImage):
        hf_image = _to_pil_from_hf_image_dict(value)
        if hf_image is None:
            return None
        value = hf_image

    return _pil_to_preview_payload(value)


def to_preview_jsonable(value: Any) -> Any:
    image_payload = _to_preview_image_payload(value)
    if image_payload is not None:
        return image_payload

    converted = to_jsonable(value)
    if converted is None or isinstance(converted, (str, int, float, bool)):
        return converted
    if isinstance(converted, dict):
        return {str(k): to_preview_jsonable(v) for k, v in converted.items()}
    if isinstance(converted, (list, tuple, set)):
        return [to_preview_jsonable(v) for v in converted]
    if isinstance(converted, (bytes, bytearray)):
        return base64.b64encode(bytes(converted)).decode("ascii")
    return str(converted)


def to_preview_jsonable_row(row: Any) -> Any:
    """Per column: a row with bytes or path keys would be taken as one image."""
    if isinstance(row, list):
        return [to_preview_jsonable_row(item) for item in row]
    if not isinstance(row, dict):
        return to_preview_jsonable(row)
    return {str(key): to_preview_jsonable(value) for key, value in row.items()}


_IMAGE_THUMBNAIL_SIZE = (384, 384)
_GENERATED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


def image_column_names(recipe: Any) -> list[str]:
    columns = recipe.get("columns") if isinstance(recipe, dict) else None
    return [
        column["name"]
        for column in (columns if isinstance(columns, list) else [])
        if isinstance(column, dict)
        and column.get("column_type") == "image"
        and isinstance(column.get("name"), str)
    ]


class _NoImage(Exception):
    """Raised, not returned: the cache below keeps only pictures."""


def _thumbnail_payload(raw_bytes: bytes) -> dict[str, Any]:
    try:
        image = _open_pil_image_from_bytes(raw_bytes)
    except Exception as exc:  # Bombs, truncated files and non-images stay as text.
        raise _NoImage from exc
    image.thumbnail(_IMAGE_THUMBNAIL_SIZE)
    return _pil_to_preview_payload(image)


@lru_cache(maxsize = 128)
def _file_thumbnail(path: str, mtime_ns: int, size: int) -> dict[str, Any]:
    """A running job is asked for its first page every few seconds: decode each file once."""
    return _thumbnail_payload(Path(path).read_bytes())


def _generated_image_payload(item: str, dataset_dir: Path | None) -> dict[str, Any] | None:
    relative = Path(item)
    if (
        dataset_dir is not None
        and relative.suffix.lower() in _GENERATED_IMAGE_SUFFIXES
        and not relative.is_absolute()
        and not relative.drive
    ):
        root = dataset_dir.resolve()
        target = (root / relative).resolve()
        if not target.is_relative_to(root / "images"):
            return None
        from fastapi import HTTPException
        from core.training.account_jobs import account_path

        try:
            account_path(str(target))
            info = target.stat()
            return dict(_file_thumbnail(str(target), info.st_mtime_ns, info.st_size))
        except (_NoImage, HTTPException, OSError, RuntimeError, ValueError, TypeError):
            return None
    else:
        try:
            raw_bytes = base64.b64decode(item, validate = True)
        except (binascii.Error, ValueError):
            return None
    try:
        return _thumbnail_payload(raw_bytes)
    except _NoImage:
        return None


def image_cell_to_preview(value: Any, *, dataset_dir: Path | None = None) -> Any:
    items = value if isinstance(value, list) else [value]
    items = [item for item in items if isinstance(item, str) and item]
    if not items:
        return value
    payload = _generated_image_payload(items[0], dataset_dir)
    if payload is None:
        return value
    if len(items) > 1:
        payload["count"] = len(items)
    return payload


def render_image_columns(
    rows: list[Any],
    columns: list[str],
    *,
    dataset_dir: Path | None = None,
) -> list[Any]:
    if not columns:
        return rows
    return [
        {
            key: image_cell_to_preview(value, dataset_dir = dataset_dir) if key in columns else value
            for key, value in row.items()
        }
        if isinstance(row, dict)
        else row
        for row in rows
    ]
