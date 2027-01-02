# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Dataset preview, format-check, and mapping-assist services."""

from __future__ import annotations

from core.training.account_jobs import (
    _dataset_builder_name,
    account_hf_token,
    account_path,
    visible_cached_path,
)
import base64
import contextvars
import copy
import errno
import io
import re
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from pathlib import Path
from typing import Optional

from fastapi import HTTPException
from loggers import get_logger

from hub.schemas.datasets import (
    AiAssistMappingRequest,
    AiAssistMappingResponse,
    CheckFormatRequest,
    CheckFormatResponse,
)
from hub.services.datasets.local import (
    DATA_EXTS,
    _TABULAR_EXTS,
    _load_local_preview_slice,
)
from hub.services.datasets.row_counts import _local_rows_key
from hub.services.datasets.viewer_rows import exact_rows, starts_with_row, viewer_split
from hub.utils.dataset_cache import (
    dataset_snapshot_from_cache_path as _shared_dataset_snapshot_from_cache_path,
    latest_cached_dataset_path as _shared_latest_cached_dataset_path,
    latest_cached_dataset_snapshot as _shared_latest_cached_dataset_snapshot,
    load_cached_hf_dataset as _shared_load_cached_hf_dataset,
    split_label_matches as _split_label_matches,
)
from hub.utils.dataset_cache import refuse_unauthorized_dataset_preview
from hub.utils import download_registry
from hub.utils.dataset_format import check_dataset_format, format_dataset_preview
from hub.utils.hf_errors import hf_error_status, modelscope_missing
from hub.utils.paths import (
    is_valid_repo_id as _is_valid_repo_id,
    normalize_path,
    resolve_dataset_path,
)
from hub.utils.hf_tokens import cached_read_refused, recording_a_request_token_fetch
from utils.datasets.audio_decode import ensure_audio_decoding
from utils.paths.path_utils import drop_shadowed_appledouble_names, names_own_place
from utils.upright import turn_upright

logger = get_logger(__name__)

_BINARY_IMAGE_PREVIEW_MAX_BYTES = 10 * 1024 * 1024
_IMAGE_PREVIEW_MAX_PIXELS = 16_000_000
_IMAGE_PREVIEW_THUMBNAIL_SIZE = (512, 512)
_LOCAL_CACHE_MISS_ERROR_CODE = "dataset_local_cache_miss"
_MISSING_DATASET_DETAIL = "This dataset is no longer on disk. Add it again or pick another dataset."


def _is_local_dataset_ref(dataset_name: str) -> bool:
    normalized = normalize_path(str(dataset_name or "").strip())
    return names_own_place(Path(normalized).expanduser())


def _datasets_reads_locally(dataset_name: str) -> bool:
    """load_dataset takes builder names and server cwd paths before the Hub; the pandas builder unpickles files."""
    return (
        not _is_valid_repo_id(dataset_name)
        or _dataset_builder_name(dataset_name)
        or Path(dataset_name).exists()
    )


def _image_pixel_count(image) -> int:
    width = max(int(getattr(image, "width", 0) or 0), 0)
    height = max(int(getattr(image, "height", 0) or 0), 0)
    return width * height


def _pil_image_has_transparency(image) -> bool:
    if "A" in image.getbands():
        extrema = image.getchannel("A").getextrema()
        return bool(extrema and extrema[0] < 255)
    if image.mode == "P":
        transparency = image.info.get("transparency")
        if transparency is None:
            return False
        if isinstance(transparency, bytes):
            return any(alpha < 255 for alpha in transparency)
        return True
    return False


def _serialize_pil_image(image):
    pixel_count = _image_pixel_count(image)
    if pixel_count > _IMAGE_PREVIEW_MAX_PIXELS:
        return (
            f"<image preview omitted, {image.width}x{image.height} pixels "
            f"exceeds {_IMAGE_PREVIEW_MAX_PIXELS:,} pixel limit>"
        )

    preview = image.copy()
    preview.thumbnail(_IMAGE_PREVIEW_THUMBNAIL_SIZE)
    buffer = io.BytesIO()
    if _pil_image_has_transparency(preview):
        preview.save(buffer, format = "PNG")
        mime = "image/png"
    else:
        preview.convert("RGB").save(buffer, format = "JPEG", quality = 85)
        mime = "image/jpeg"
    return {
        "type": "image",
        "mime": mime,
        "width": preview.width,
        "height": preview.height,
        "data": base64.b64encode(buffer.getvalue()).decode("ascii"),
    }


def _serialize_binary_value(data):
    if len(data) > _BINARY_IMAGE_PREVIEW_MAX_BYTES:
        return (
            f"<binary data omitted, {len(data)} bytes exceeds "
            f"{_BINARY_IMAGE_PREVIEW_MAX_BYTES:,} byte preview limit>"
        )

    try:
        from PIL import Image as PILImageModule
        with PILImageModule.open(io.BytesIO(data)) as image:
            if _image_pixel_count(image) <= _IMAGE_PREVIEW_MAX_PIXELS:
                image = turn_upright(image)
            return _serialize_pil_image(image)
    except Exception:
        return f"<binary data, {len(data)} bytes>"


def _is_sample_sequence(samples) -> bool:
    # A list from the JSON path or a numpy array from the decoder; never text, bytes or a nested cell.
    return hasattr(samples, "__len__") and not isinstance(
        samples, (str, bytes, bytearray, memoryview, dict)
    )


def _serialize_decoded_audio(value):
    samples = value.get("array")
    if samples is None:
        samples = []
    rate = value.get("sampling_rate")
    try:
        seconds = len(samples) / rate if rate else None
    except (TypeError, ZeroDivisionError):
        seconds = None
    detail = f"{len(samples)} samples"
    if rate:
        detail += f" @ {rate} Hz"
    if seconds is not None:
        detail += f", {seconds:.1f}s"
    return f"<audio, {detail}>"


def _serialize_preview_value(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    if isinstance(value, (bytes, bytearray, memoryview)):
        return _serialize_binary_value(value)

    try:
        from PIL.Image import Image as PILImage
        if isinstance(value, PILImage):
            return _serialize_pil_image(value)
    except Exception:
        pass

    if isinstance(value, dict):
        # Undecoded HF Image/Audio cells are {"bytes": b"...", "path": ...}.
        raw = value.get("bytes")
        if isinstance(raw, (bytes, bytearray, memoryview)) and not (
            value.keys() - {"bytes", "path"}
        ):
            return _serialize_binary_value(raw)
        # Decoded audio is a float per sample; tens of MB of JSON kills the client.
        if "sampling_rate" in value and _is_sample_sequence(value.get("array")):
            return _serialize_decoded_audio(value)
        return {str(key): _serialize_preview_value(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [_serialize_preview_value(item) for item in value]

    return str(value)


class _DecodedPreviewRows:
    """Caches decoded rows per request: detectors re-read them and every read re-decodes Image/Audio cells."""

    def __init__(self, dataset):
        self._dataset = dataset
        self._rows = {}

    def _row(self, index):
        row = self._rows.get(index)
        if row is None:
            row = self._rows[index] = self._dataset[index]
        return dict(row) if isinstance(row, dict) else row

    def __len__(self):
        return len(self._dataset)

    def __iter__(self):
        for index in range(len(self._dataset)):
            yield self._row(index)

    def __getitem__(self, key):
        if type(key) is int and 0 <= key < len(self._dataset):
            return self._row(key)
        return self._dataset[key]

    def __getattr__(self, name):
        return getattr(self._dataset, name)


def _decode_preview_rows_once(preview_slice):
    from datasets import Dataset
    return _DecodedPreviewRows(preview_slice) if type(preview_slice) is Dataset else preview_slice


def _grpo_warning(rows) -> Optional[str]:
    from datasets import Dataset
    from core.training.grpo import auto_columns_warning
    try:
        return auto_columns_warning(rows) if type(rows) is Dataset else None
    except Exception as e:
        logger.warning(f"GRPO column check failed (non-fatal): {e}")
        return None


def _serialize_preview_rows(
    rows,
    pictures = None,
    picture_column = None,
    text_column = None,
):
    """Without a ``picture_column`` the user picks it, so any other column than the text can be it."""

    def cell(column, value):
        if pictures is None or column == text_column or picture_column not in (None, column):
            return _serialize_preview_value(value)
        if isinstance(value, list):
            return [_own_picture_preview(item, pictures) for item in value]
        return _own_picture_preview(value, pictures)

    return [{str(key): cell(key, value) for key, value in dict(row).items()} for row in rows]


def _own_picture_preview(value, pictures):
    from PIL import Image
    try:
        opened = pictures.open(value)
        if opened is not None:
            with opened, Image.open(opened) as image:
                if _image_pixel_count(image) <= _IMAGE_PREVIEW_MAX_PIXELS:
                    image = turn_upright(image)
                return _serialize_pil_image(image)
    except Exception:  # noqa: BLE001 - text, or a picture that training reports
        pass
    return _serialize_preview_value(value)


def _pictures_beside(dataset_name: str):
    from utils.datasets.own_pictures import own_pictures
    from utils.datasets.saved import saved_split_folder
    from utils.paths import dataset_files_in_dir

    try:
        path = resolve_dataset_path(dataset_name)
        if not path.is_dir():
            return own_pictures([path]) if path.is_file() else None
        return None if saved_split_folder(path) else own_pictures(dataset_files_in_dir(path))
    except (OSError, ValueError):
        return None


def _latest_cached_dataset_snapshot(
    repo_id: str, local_path: Optional[str] = None
) -> Optional[Path]:
    if local_path:
        return _shared_dataset_snapshot_from_cache_path(local_path, repo_id)
    return _shared_latest_cached_dataset_snapshot(repo_id, local_path)


def _repo_file_label_tokens(path: str) -> set[str]:
    return {token for token in re.split(r"[^a-z0-9]+", path.lower()) if token}


def _repo_file_matches_label(path: str, label: str) -> bool:
    return label.strip().lower() in _repo_file_label_tokens(path)


def _repo_file_matches_split(path: str, split: str) -> bool:
    return _split_label_matches(path, split)


def _repo_file_has_other_common_split(path: str, train_split: str) -> bool:
    requested = train_split.strip().lower()
    return any(
        label != requested and _repo_file_matches_split(path, label)
        for label in ("train", "validation", "valid", "dev", "eval", "test")
    )


def _select_tier1_repo_file(
    files: list[str],
    *,
    subset: Optional[str],
    train_split: str,
    allow_unlabeled_fallback: bool = False,
) -> Optional[str]:
    # "._train.parquet" sorts first and would be handed to the single-file preview load.
    data_files = sorted(
        f
        for f in drop_shadowed_appledouble_names(list(files))
        if any(f.lower().endswith(ext) for ext in DATA_EXTS)
    )
    if not data_files:
        return None
    tabular_files = [f for f in data_files if any(f.lower().endswith(ext) for ext in _TABULAR_EXTS)]
    candidates = tabular_files or data_files
    if subset:
        candidates = [f for f in candidates if _repo_file_matches_label(f, subset)]
        if not candidates:
            return None
    split_candidates = [f for f in candidates if _repo_file_matches_split(f, train_split)]
    if split_candidates:
        return split_candidates[0]
    if (
        allow_unlabeled_fallback
        and len(candidates) == 1
        and not _repo_file_has_other_common_split(candidates[0], train_split)
    ):
        return candidates[0]
    return None


def _load_cached_hf_preview_slice(request: CheckFormatRequest, preview_size: int):
    if not _is_valid_repo_id(request.dataset_name):
        return None
    snapshot = _latest_cached_dataset_snapshot(
        request.dataset_name,
        request.local_path,
    )
    if snapshot is None:
        return None
    try:
        preview = _shared_load_cached_hf_dataset(
            request.dataset_name,
            str(snapshot),
            subset = request.subset,
            split = request.train_split or "train",
            row_limit = preview_size,
        )
    except Exception as exc:
        logger.debug("Cached dataset preview failed for %s: %s", snapshot, exc)
        return None
    if not len(preview):
        return None
    return preview.select(range(min(preview_size, len(preview)))), None


def _load_processed_hf_preview_slice(
    request: CheckFormatRequest,
    preview_size: int,
    hf_token: Optional[str] = None,
):
    if not _is_valid_repo_id(request.dataset_name):
        return None
    local_path = request.local_path
    if not local_path:
        cached_path = _shared_latest_cached_dataset_path(request.dataset_name)
        if cached_path is None:
            return None
        local_path = str(cached_path)
    dataset = _shared_load_cached_hf_dataset(
        request.dataset_name,
        local_path,
        subset = request.subset,
        split = request.train_split or "train",
        token = hf_token,
    )
    total_rows = len(dataset)
    preview_slice = dataset.select(range(min(preview_size, total_rows)))
    return preview_slice, total_rows


def _cached_preview_visible(request: CheckFormatRequest) -> bool:
    # A cache hit is not authorization: the shared cache holds other accounts' private repos.
    from hub.services.models import account_access

    if not account_access.managed_account():
        return True
    if account_access.model_visible(request.dataset_name, repo_type = "dataset"):
        return True
    local_path = getattr(request, "local_path", None)
    return bool(local_path) and account_access.model_visible(
        str(local_path),
        repo_type = "dataset",
    )


def _load_any_cached_hf_preview_slice(
    request: CheckFormatRequest,
    preview_size: int,
    hf_token: Optional[str] = None,
):
    if not _cached_preview_visible(request):
        return None
    cached_preview = _load_cached_hf_preview_slice(request, preview_size)
    if cached_preview is None:
        try:
            cached_preview = _load_processed_hf_preview_slice(request, preview_size, hf_token)
        except Exception as exc:
            logger.debug(
                "Processed dataset cache preview failed for %s: %s",
                request.dataset_name,
                exc,
            )
            return None
    if cached_preview is None:
        return None
    # Shared gate, not the raw check: a cached PUBLIC dataset is already allowed.
    if cached_read_refused(
        hf_token,
        repo_id = request.dataset_name,
        repo_type = "dataset",
        is_cached = lambda: True,
    ):
        return None
    return cached_preview


_VIEWER_MAX_ROWS = 100
_VIEWER_MEDIA_TYPES = ("Image", "Audio", "Video", "Pdf")


def _viewer_server(split: str) -> Optional[str]:
    import os

    from utils.hf_endpoint import _DEFAULT_HF_ENDPOINT, browser_hf_endpoint, get_hf_datasets_server
    from utils.hub_settings import MODELSCOPE, active_source
    from utils.utils import hf_env_offline

    if (
        hf_env_offline()
        or active_source() == MODELSCOPE
        or (
            browser_hf_endpoint() != _DEFAULT_HF_ENDPOINT
            and not os.environ.get("HF_DATASETS_SERVER")
        )
        or not re.fullmatch(r"[\w.-]+", split)
    ):
        return None
    return get_hf_datasets_server()


def _get_viewer_rows(
    server: str, dataset: str, config: str, split: str, length: int, hf_token, timeout: float
):
    import httpx
    return httpx.get(
        # /rows, not /first-rows: first-rows caps its answer by size and returns as few as 28 rows.
        f"{server}/rows",
        params = {
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": 0,
            "length": length,
        },
        headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else None,
        timeout = timeout,
    )


def _viewer_rows(request: CheckFormatRequest, hf_token, preview_size: int) -> Optional[list]:
    import json

    split = request.train_split or "train"
    server = _viewer_server(split) if preview_size <= _VIEWER_MAX_ROWS else None
    if server is None:
        return None
    try:
        response = _get_viewer_rows(
            server,
            request.dataset_name,
            request.subset or "default",
            split,
            preview_size,
            hf_token,
            10,
        )
        body = response.json() if response.status_code == 200 else None
    except Exception as e:
        logger.info(
            "Dataset viewer rows unavailable: %s",
            download_registry.scrub_secrets(str(e), hf_token = hf_token),
        )
        return None
    body = body or {}
    entries = body.get("rows") or []
    expected = min(preview_size, body.get("num_rows_total") or preview_size)
    features = json.dumps(body.get("features") or [])
    if (
        not entries
        or len(entries) < expected
        or any(entry.get("truncated_cells") for entry in entries)
        or any(f'"_type": "{kind}"' in features for kind in _VIEWER_MEDIA_TYPES)
    ):
        return None
    return [entry["row"] for entry in entries[:preview_size]]


_CHECK_VIEWER_WAIT_S = 2.5
# Longer than the wait, so a slow request counts as a wait that ran out.
_CHECK_VIEWER_HTTP_S = 2 * _CHECK_VIEWER_WAIT_S
_CHECK_VIEWER_PAUSE_S = 5 * 60
_PARQUET_FOOTER_LIMIT = 512 * 1024
_check_viewer_timeouts = 0
_check_viewer_paused_until = 0.0
_check_viewer_pool = ThreadPoolExecutor(max_workers = 4, thread_name_prefix = "viewer-rows")


def _repo_file_range(
    dataset: str,
    path: str,
    revision: str,
    hf_token,
    *,
    size: int,
    tail: bool = False,
) -> bytes:
    import httpx
    from huggingface_hub import hf_hub_url

    byte_range = f"bytes=-{size}" if tail else f"bytes=0-{size - 1}"
    headers = {"Range": byte_range, "Accept-Encoding": "identity"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    url = hf_hub_url(dataset, path, repo_type = "dataset", revision = revision)
    with httpx.stream(
        "GET", url, headers = headers, timeout = _CHECK_VIEWER_HTTP_S, follow_redirects = True
    ) as response:
        response.raise_for_status()
        if not tail:
            # A server may ignore the range, but we still need only the prefix.
            return next(response.iter_bytes(size), b"")
        served_range = re.fullmatch(
            r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
        )
        if response.status_code != 206 or not served_range:
            return b""
        start, end, total = map(int, served_range.groups())
        if end != total - 1 or start != max(0, total - size):
            return b""
        data = next(response.iter_bytes(size), b"")
        return data if len(data) == min(size, total) else b""


def _repo_file_head(dataset: str, path: str, revision: str, hf_token) -> str:
    head = _repo_file_range(dataset, path, revision, hf_token, size = 64 * 1024)
    return head.decode("utf-8", errors = "ignore")


def _parquet_shard_rows(dataset: str, path: str, revision: str, hf_token) -> int:
    from pyarrow.parquet import read_metadata

    tail = _repo_file_range(
        dataset, path, revision, hf_token, size = _PARQUET_FOOTER_LIMIT, tail = True
    )
    if len(tail) < 8 or tail[-4:] != b"PAR1":
        return 0
    metadata_size = int.from_bytes(tail[-8:-4], "little")
    if metadata_size > len(tail) - 8:
        return 0
    return read_metadata(io.BytesIO(tail)).num_rows


def _fetch_streamed_rows_from_viewer(
    request: CheckFormatRequest,
    hf_token,
    preview_size: int,
    server: str,
    allow_unlabeled_tier1_fallback: bool,
) -> Optional[list]:
    from datasets.info import DatasetInfosDict
    from huggingface_hub import HfApi

    split = request.train_split or "train"
    api = HfApi()
    info = api.dataset_info(request.dataset_name, token = hf_token, timeout = _CHECK_VIEWER_HTTP_S)
    files = [item.rfilename for item in info.siblings or []]
    card = info.card_data.to_dict() if info.card_data else {}
    # Raises for a column type the installed datasets cannot load; the stream then reports it.
    DatasetInfosDict.from_dataset_card_data(copy.deepcopy(card))
    source = viewer_split(
        request.dataset_name,
        files,
        card,
        subset = request.subset,
        split = split,
        tier1_file = _select_tier1_repo_file(
            files,
            subset = request.subset,
            train_split = split,
            allow_unlabeled_fallback = allow_unlabeled_tier1_fallback,
        ),
    )
    if source is None:
        return None
    needs_shard_count = source.file_by_name and source.more_files
    if needs_shard_count and not source.first_file.lower().endswith(".parquet"):
        return None
    response = _get_viewer_rows(
        server,
        request.dataset_name,
        source.config,
        split,
        preview_size,
        hf_token,
        _CHECK_VIEWER_HTTP_S,
    )
    if response.status_code != 200 or response.headers.get("x-revision") != info.sha:
        return None
    rows = exact_rows(response.json(), card, source, preview_size)
    # For JSON files the viewer may serve older rows, another column order, or another split's number types.
    if rows and source.first_file.lower().endswith((".json", ".jsonl")):
        head = _repo_file_head(request.dataset_name, source.first_file, info.sha, hf_token)
        if not starts_with_row(head, rows[0]):
            return None
    if rows and needs_shard_count:
        # The viewer crosses shard boundaries, but the single-file reader stops at EOF.
        count = _parquet_shard_rows(request.dataset_name, source.first_file, info.sha, hf_token)
        if count < len(rows):
            return None
    return rows


def _streamed_rows_from_viewer(
    request: CheckFormatRequest, hf_token, preview_size: int, allow_unlabeled_tier1_fallback: bool
) -> Optional[list]:
    global _check_viewer_timeouts, _check_viewer_paused_until
    if time.monotonic() < _check_viewer_paused_until:
        return None
    try:
        server = _viewer_server(request.train_split or "train")
        if server is None:
            return None
        future = _check_viewer_pool.submit(
            contextvars.copy_context().run,
            _fetch_streamed_rows_from_viewer,
            request,
            hf_token,
            preview_size,
            server,
            allow_unlabeled_tier1_fallback,
        )
        try:
            rows = future.result(timeout = _CHECK_VIEWER_WAIT_S)
            _check_viewer_timeouts = 0
            return rows
        except FutureTimeoutError:
            future.cancel()
            _check_viewer_timeouts += 1
            if _check_viewer_timeouts >= 2:
                _check_viewer_timeouts = 0
                _check_viewer_paused_until = time.monotonic() + _CHECK_VIEWER_PAUSE_S
            logger.info("Dataset viewer rows took too long; streaming the preview")
    except Exception as e:
        logger.info(
            "Dataset viewer rows unavailable: %s",
            download_registry.scrub_secrets(str(e), hf_token = hf_token),
        )
    return None


def load_preview_slice(
    request: CheckFormatRequest,
    hf_token,
    preview_size: int,
    *,
    allow_unlabeled_tier1_fallback: bool = False,
    viewer_rows: bool = False,
    viewer_if_same: bool = False,
):
    """hf_token and the request paths must already be resolved for the account."""
    from itertools import islice

    # An audio column decodes on the first preview row, so this precedes every tier.
    ensure_audio_decoding()

    try:
        dataset_path = resolve_dataset_path(request.dataset_name)
    except ValueError as e:
        # A malformed path is a client error: 400, not 500.
        raise HTTPException(status_code = 400, detail = str(e)) from e
    total_rows = None

    dataset_exists = dataset_path.exists()
    if not dataset_exists and _is_local_dataset_ref(request.dataset_name):
        raise HTTPException(status_code = 404, detail = _MISSING_DATASET_DETAIL)
    # Not a local dataset, so every reader below hands the name to ``datasets`` as a Hub id.
    if not dataset_exists and _datasets_reads_locally(request.dataset_name):
        raise HTTPException(status_code = 400, detail = "Invalid dataset name")

    # Both streaming tiers run ahead of the guarded cache reader, so the gate stands in front of them.
    if not dataset_exists:
        refuse_unauthorized_dataset_preview(
            hf_token,
            request.dataset_name,
            # Prefer-local requests read the cache or 404 with no network, so skip the probe.
            offline = bool(request.prefer_local_cache),
        )
    if dataset_exists:
        train_split = request.train_split or "train"
        preview_slice, total_rows = _load_local_preview_slice(
            dataset_path = dataset_path,
            train_split = train_split,
            preview_size = preview_size,
        )
    else:
        from datasets import Dataset, load_dataset

        cached_preview = (
            _load_any_cached_hf_preview_slice(request, preview_size, hf_token)
            if request.prefer_local_cache
            else None
        )
        if cached_preview is not None:
            preview_slice, total_rows = cached_preview
        elif request.prefer_local_cache:
            raise HTTPException(
                status_code = 404,
                detail = {
                    "code": _LOCAL_CACHE_MISS_ERROR_CODE,
                    "message": "Dataset is not available in the local cache.",
                },
            )
        elif viewer_rows and (viewer := _viewer_rows(request, hf_token, preview_size)):
            preview_slice = Dataset.from_list(viewer)
        elif viewer_if_same and (
            viewer := _streamed_rows_from_viewer(
                request, hf_token, preview_size, allow_unlabeled_tier1_fallback
            )
        ):
            preview_slice = Dataset.from_list(viewer)
        else:
            preview_slice = None

            try:
                from huggingface_hub import HfApi

                api = HfApi()
                repo_files = api.list_repo_files(
                    request.dataset_name,
                    repo_type = "dataset",
                    token = hf_token,
                )
                train_split = request.train_split or "train"
                first_file = _select_tier1_repo_file(
                    repo_files,
                    subset = request.subset,
                    train_split = train_split,
                    allow_unlabeled_fallback = allow_unlabeled_tier1_fallback,
                )
                if first_file:
                    logger.info(f"Tier 1: loading single file {first_file}")
                    load_kwargs = {
                        "path": request.dataset_name,
                        "data_files": {train_split: [first_file]},
                        "split": train_split,
                        "streaming": True,
                        "token": hf_token,
                    }

                    # Wraps only the call that can write the datasets cache, so a failed listing leaves no record.
                    with recording_a_request_token_fetch(hf_token, request.dataset_name, "dataset"):
                        streamed_ds = load_dataset(**load_kwargs)
                        rows = list(islice(streamed_ds, preview_size))
                    if rows:
                        preview_slice = Dataset.from_list(rows)
            except Exception as e:
                logger.warning(
                    "Tier 1 (single-file) failed: %s",
                    download_registry.scrub_secrets(str(e), hf_token = hf_token),
                )

        if preview_slice is None:
            logger.info("Tier 2: falling back to full streaming load_dataset")
            try:
                load_kwargs = {
                    "path": request.dataset_name,
                    "split": request.train_split or "train",
                    "streaming": True,
                    "token": hf_token,
                }
                if request.subset:
                    load_kwargs["name"] = request.subset

                # Tier 2 reaches the network on its own, whether or not tier 1 ran.
                with recording_a_request_token_fetch(hf_token, request.dataset_name, "dataset"):
                    streamed_ds = load_dataset(**load_kwargs)

                    rows = list(islice(streamed_ds, preview_size))
                if not rows:
                    raise HTTPException(
                        status_code = 400,
                        detail = "Dataset appears to be empty or could not be streamed",
                    )

                preview_slice = Dataset.from_list(rows)
                total_rows = None
            except Exception:
                cached_preview = _load_any_cached_hf_preview_slice(
                    request,
                    preview_size,
                    hf_token,
                )
                if cached_preview is None:
                    raise
                preview_slice, total_rows = cached_preview
    return preview_slice, total_rows


def _start_hub_rows_lookup(request: CheckFormatRequest, hf_token):
    if request.prefer_local_cache or _is_local_dataset_ref(request.dataset_name):
        return None
    try:
        if resolve_dataset_path(request.dataset_name).exists() or _datasets_reads_locally(
            request.dataset_name
        ):
            return None
        from hub.services.datasets.row_counts import start_hub_split_rows
        return start_hub_split_rows(
            request.dataset_name, request.subset, request.train_split, hf_token
        )
    except Exception:
        return None


_media_rows_pool = ThreadPoolExecutor(max_workers = 2, thread_name_prefix = "media-rows")
_media_rows: "OrderedDict[tuple, Optional[dict]]" = OrderedDict()


def _media_row_of(path: Path) -> Optional[dict]:
    from utils.datasets import chat_media

    key = _local_rows_key(path)
    if key is not None and (known := _media_rows.get(key, path)) is not path:
        return known
    read = {
        ".json": chat_media.first_media_line,
        ".jsonl": chat_media.first_media_line,
        ".parquet": chat_media.first_media_row_of_parquet,
    }.get(path.suffix.lower())
    row = read(path) if read else None
    if key is not None:
        _media_rows[key] = row
        while len(_media_rows) > 8:
            _media_rows.popitem(last = False)
    return row


def _start_media_search(dataset_name: str):
    from utils.datasets.chat_media import SCAN_MAX_BYTES
    from utils.paths import dataset_files_in_dir

    if not _is_local_dataset_ref(dataset_name):
        return None
    try:
        # Here, not in the thread: the path depends on the account of the request.
        path = resolve_dataset_path(dataset_name)
        files, left = [], SCAN_MAX_BYTES
        for file in dataset_files_in_dir(path) if path.is_dir() else [path]:
            if left <= 0:
                break
            files.append(file)
            left -= file.stat().st_size
    except (OSError, ValueError):
        return None
    return _media_rows_pool.submit(lambda: next(filter(None, map(_media_row_of, files)), None))


def _later_media_row(media_search, rows, columns) -> Optional[dict]:
    first = next(iter(rows), None) or {}
    if media_search is None or not any(isinstance(first.get(c), list) for c in columns):
        return None
    try:
        row = media_search.result()
    except Exception as e:
        logger.warning(f"Search for pictures in later rows failed (non-fatal): {e}")
        return None
    return row and {column: row.get(column) for column in columns}


def check_format_response(
    request: CheckFormatRequest,
    hf_token: Optional[str] = None,
    *,
    allow_unlabeled_tier1_fallback: bool = False,
) -> CheckFormatResponse:
    """Plain def so FastAPI runs the blocking dataset IO in a thread pool, not on the event loop."""
    hf_token = account_hf_token(hf_token)
    account_path(request.dataset_name, reference = True)
    visible_cached_path(getattr(request, "local_path", None), "dataset")
    try:
        PREVIEW_SIZE = 10

        logger.info(f"Checking format for dataset: {request.dataset_name}")

        # A streamed preview has no total; the Hub's is read only after the preview's access gate passed.
        hub_rows = _start_hub_rows_lookup(request, hf_token)
        media_search = _start_media_search(request.dataset_name)
        preview_slice, total_rows = load_preview_slice(
            request,
            hf_token,
            PREVIEW_SIZE,
            allow_unlabeled_tier1_fallback = allow_unlabeled_tier1_fallback,
            viewer_if_same = True,
        )
        if total_rows is None and hub_rows is not None:
            total_rows = hub_rows()
        raw_slice, preview_slice = preview_slice, _decode_preview_rows_once(preview_slice)

        more_rows = total_rows is None or total_rows > PREVIEW_SIZE
        # A text model trains on the names, so its preview shows them.
        pictures = _pictures_beside(request.dataset_name) if request.is_vlm else None
        result = check_dataset_format(
            preview_slice,
            is_vlm = request.is_vlm,
            more_rows = more_rows,
            source = request.dataset_name if _is_local_dataset_ref(request.dataset_name) else None,
            pictures = pictures,
        )
        if more_rows and not (result.get("is_image") or result.get("is_audio")):
            later = _later_media_row(media_search, preview_slice, result["columns"])
            if later:
                result = check_dataset_format([later], is_vlm = request.is_vlm, pictures = pictures)

        logger.info(
            f"Format check result: requires_mapping={result['requires_manual_mapping']}, format={result['detected_format']}, is_image={result.get('is_image', False)}"
        )

        shown = (
            pictures,
            result.get("detected_image_column"),
            result.get("detected_text_column"),
        )
        preview_samples = None
        if not result["requires_manual_mapping"]:
            if result.get("suggested_mapping"):
                # Heuristic-detected: show raw data so columns match the response (stripping happens at training).
                preview_samples = _serialize_preview_rows(preview_slice, *shown)
            else:
                try:
                    processed = format_dataset_preview(preview_slice)
                    preview_samples = _serialize_preview_rows(processed, *shown)
                except Exception as e:
                    logger.warning(f"Processed preview generation failed (non-fatal): {e}")
                    preview_samples = _serialize_preview_rows(preview_slice, *shown)
        else:
            preview_samples = _serialize_preview_rows(preview_slice, *shown)

        warning = result.get("warning")
        image_col = result.get("detected_image_column")
        if image_col and image_col in (result.get("columns") or []):
            try:
                sample_val = preview_slice[0][image_col]
                if isinstance(sample_val, str) and sample_val.startswith(("http://", "https://")):
                    url_warning = (
                        "This dataset contains image URLs instead of embedded images. "
                        "Images will be downloaded during training, which may be slow for large datasets."
                    )
                    logger.info(f"URL-based image column detected: {image_col}")
                    warning = f"{warning} {url_warning}" if warning else url_warning
            except Exception:
                pass

        return CheckFormatResponse(
            requires_manual_mapping = result["requires_manual_mapping"],
            detected_format = result["detected_format"],
            columns = result["columns"],
            is_image = result.get("is_image", False),
            is_audio = result.get("is_audio", False),
            multimodal_columns = result.get("multimodal_columns"),
            suggested_mapping = result.get("suggested_mapping"),
            detected_image_column = result.get("detected_image_column"),
            detected_audio_column = result.get("detected_audio_column"),
            detected_text_column = result.get("detected_text_column"),
            detected_speaker_column = result.get("detected_speaker_column"),
            chat_column = result.get("chat_column"),
            preview_samples = preview_samples,
            total_rows = total_rows,
            warning = warning,
            grpo_warning = None
            if result.get("is_image") or result.get("is_audio")
            else _grpo_warning(raw_slice),
        )

    except HTTPException:
        raise
    except Exception as e:
        scrubbed = modelscope_missing(e, request.dataset_name) or download_registry.scrub_secrets(
            str(e), hf_token = hf_token
        )
        # Missing/gated/bad-token and malformed names are client errors, not 500s.
        status = hf_error_status(e)
        if (
            status is None
            and isinstance(e, OSError)
            and getattr(e, "errno", None) == errno.ENAMETOOLONG
        ):
            status, scrubbed = 400, "Invalid dataset name"
        elif status is None and isinstance(e, FileNotFoundError):
            # datasets raises DatasetNotFoundError (FileNotFoundError) for missing/gated.
            status = 404
        elif status is None and isinstance(e, ValueError):
            status = 400
        if status is not None:
            raise HTTPException(status_code = status, detail = scrubbed)
        logger.error("Error checking dataset format: %s", scrubbed)
        raise HTTPException(
            status_code = 500,
            detail = "Failed to check dataset format: " + scrubbed,
        )


def ai_assist_mapping_response(
    request: AiAssistMappingRequest, hf_token: Optional[str] = None
) -> AiAssistMappingResponse:
    hf_token = account_hf_token(hf_token)
    account_path(request.dataset_name, reference = True)
    visible_cached_path(getattr(request, "local_path", None), "dataset")
    try:
        from hub.utils.llm_assist import llm_conversion_advisor

        truncated = [
            {col: str(s.get(col, ""))[:200] for col in request.columns} for s in request.samples[:5]
        ]

        result = llm_conversion_advisor(
            column_names = request.columns,
            samples = truncated,
            dataset_name = request.dataset_name,
            hf_token = hf_token,
            model_name = request.model_name,
            model_type = request.model_type,
        )

        if result and result.get("success"):
            return AiAssistMappingResponse(
                success = True,
                suggested_mapping = result.get("suggested_mapping"),
                system_prompt = result.get("system_prompt"),
                user_template = result.get("user_template"),
                assistant_template = result.get("assistant_template"),
                label_mapping = result.get("label_mapping"),
                dataset_type = result.get("dataset_type"),
                is_conversational = result.get("is_conversational"),
                user_notification = result.get("user_notification"),
                warning = result.get("warning"),
            )

        return AiAssistMappingResponse(
            success = False,
            warning = (result or {}).get("warning")
            or "AI could not determine column roles. Please assign them manually.",
        )

    except Exception as e:
        scrubbed = download_registry.scrub_secrets(str(e), hf_token = hf_token)
        status = hf_error_status(e)
        if status is None and isinstance(e, FileNotFoundError):
            status = 404
        elif status is None and isinstance(e, ValueError):
            status = 400
        if status is not None:
            raise HTTPException(status_code = status, detail = scrubbed)
        logger.error("AI assist mapping failed: %s", scrubbed)
        raise HTTPException(
            status_code = 500,
            detail = "AI assist failed: " + scrubbed,
        )
