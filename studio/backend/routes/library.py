# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Library API over uploads, attachments, media, models and sandbox files; sources in core.library."""

import contextlib
import gzip
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from typing import Literal, Optional
from urllib.parse import quote, urlencode

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import Field, field_validator
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from auth.authentication import (
    authenticated_via_api_key,
    get_current_subject,
    request_admitted_without_credential,
    subject_for_header_or_query_token,
)
from core import library
from hub.services.models import account_access
from loggers import get_logger
from storage import library_db
from storage.studio_db import ChatMessageProtectedError
from utils.account_context import run_as
from utils.lazy_model import BaseModel
from utils.upload_limits import LIBRARY_UPLOAD_MAX_BYTES
from utils.utils import log_and_http_error, safe_curated_detail

logger = get_logger(__name__)

router = APIRouter()

_MAX_UPLOAD_BYTES = LIBRARY_UPLOAD_MAX_BYTES
_CHUNK_BYTES = 1024 * 1024
# Only raster/audio/video inline, so svg/html can't run script; exact types, never prefix match.
_INLINE_IMAGE_TYPES = frozenset(
    {"image/png", "image/jpeg", "image/gif", "image/webp", "image/avif"}
)
_NOSNIFF = {"X-Content-Type-Options": "nosniff"}


def _playable(content_type: Optional[str]) -> Optional[str]:
    value = library.media_type(content_type)
    known = library.content_types().values()
    return value if value in known and value.startswith(("audio/", "video/")) else None


def _inline_type(content_type: str) -> Optional[str]:
    value = library.media_type(content_type)
    return value if value in _INLINE_IMAGE_TYPES else _playable(value)


def _model_ref(item_id: str) -> Optional[tuple[str, str]]:
    kind, _, rest = item_id.partition(":")
    origin, sep, path = rest.partition(":")
    return (origin, path) if kind == "model" and sep and path else None


def _for_caller(item_id: str, via_api_key: bool) -> str:
    """API-key callers get a fine-tune reference that _from_caller reverses."""
    from hub.utils.host_paths import cache_reference, host_paths_visible

    ref = _model_ref(item_id)
    if ref is None or host_paths_visible(via_api_key):
        return item_id
    return f"model:{ref[0]}:{cache_reference(ref[1])}"


def _from_caller(item_id: str) -> str:
    from hub.utils.host_paths import resolve_host_path_reference

    ref = _model_ref(item_id)
    path = resolve_host_path_reference(ref[1]) if ref else None
    return f"model:{ref[0]}:{path}" if path else item_id


def _items_for_caller(items: list[dict], via_api_key: bool) -> list[dict]:
    from hub.utils.host_paths import (
        cache_reference,
        host_paths_visible,
        redact_inventory_host_paths,
    )

    if host_paths_visible(via_api_key):
        return items
    shown = []
    for item in items:
        item = {**item, "id": _for_caller(item["id"], via_api_key)}
        base = (item.get("model") or {}).get("baseModel")
        if isinstance(base, str) and os.path.isabs(base):
            item["model"] = {**item["model"], "baseModel": cache_reference(base)}
        made_with = (item.get("audio") or {}).get("model")
        if isinstance(made_with, str) and os.path.isabs(made_with):
            item["audio"] = {**item["audio"], "model": cache_reference(made_with)}
        media_model = (item.get("media") or {}).get("model")
        if isinstance(media_model, str) and os.path.isabs(media_model):
            item["media"] = {**item["media"], "model": cache_reference(media_model)}
        shown.append(item)
    return redact_inventory_host_paths(shown, via_api_key = via_api_key)


class _ItemIdModel(BaseModel):
    @field_validator("id", check_fields = False)
    @classmethod
    def _resolve_id(cls, value: str) -> str:
        return _from_caller(value)


class ItemPatch(_ItemIdModel):
    id: str = Field(max_length = 4096)
    name: Optional[str] = Field(default = None, min_length = 1, max_length = 255)
    favorite: Optional[bool] = None
    folderId: Optional[str] = Field(default = None, min_length = 1, max_length = 64)


class ItemRef(_ItemIdModel):
    id: str = Field(max_length = 4096)


class ItemDelete(ItemRef):
    # The listed file's fingerprint, so a delete never takes one made at its path since.
    fingerprint: Optional[str] = Field(default = None, max_length = 256)


class LocationRef(BaseModel):
    key: str = Field(max_length = 32)


class ProjectCopy(_ItemIdModel):
    id: str = Field(max_length = 4096)
    projectId: str = Field(max_length = 256)


class FolderCreate(BaseModel):
    name: str = Field(min_length = 1, max_length = 255)
    parentId: Optional[str] = Field(default = None, min_length = 1, max_length = 64)


class FolderPatch(BaseModel):
    name: Optional[str] = Field(default = None, min_length = 1, max_length = 255)
    parentId: Optional[str] = Field(default = None, min_length = 1, max_length = 64)


class TextContent(BaseModel):
    text: str = Field(max_length = 5_000_000)
    encoding: Literal["utf-8", "utf-16le", "utf-16be"] = "utf-8"


def _json_bytes(value) -> bytes:
    text = json.dumps(
        value,
        ensure_ascii = False,
        allow_nan = False,
        separators = (",", ":"),
        default = jsonable_encoder,
    )
    return text.encode("utf-8")


def _held_tags(request: Request) -> set[str]:
    return {tag.strip() for tag in request.headers.get("if-none-match", "").split(",")}


@router.get("")
def get_library(
    request: Request,
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
) -> Response:
    """Its ETag leaves out the free disk space, which changes all the time."""
    from hub.utils.host_paths import redact_inventory_host_paths

    items = library.list_items()
    disk = redact_inventory_host_paths(library.disk_usage(), via_api_key = via_api_key)
    listing = _json_bytes(
        {
            "items": _items_for_caller(items, via_api_key),
            "folders": library_db.list_folders(),
            "unlistedBytes": library.unlisted_bytes(items),
        }
    )
    etag = f'W/"{hashlib.sha256(listing).hexdigest()[:32]}"'
    # no-store: the page keeps the list and its tag in memory, never in the browser's disk cache.
    headers = {"Cache-Control": "no-store", "ETag": etag, "Vary": "Accept-Encoding"}
    if etag in _held_tags(request):
        return Response(status_code = 304, headers = headers)
    body = listing[:-1] + b',"disk":' + _json_bytes(disk) + b"}"
    if "gzip" in request.headers.get("accept-encoding", ""):
        body = gzip.compress(body, compresslevel = 4)
        headers["Content-Encoding"] = "gzip"
    return Response(content = body, media_type = "application/json", headers = headers)


@router.get("/favorites")
def get_favorites(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
) -> dict:
    """Favorite item ids alone, for pages that mark favorites without listing every source. Only
    those the source still has: a gallery or chat can delete one without the Library."""
    library.pins_to_favorites()
    ids: dict[str, None] = {}
    for item_id, fingerprint in library_db.favorite_fingerprints().items():
        if item_id in ids:
            continue
        if _still_there(item_id, fingerprint):
            ids.update(dict.fromkeys(library.attachment_versions(item_id) or [item_id]))
    return {"ids": [_for_caller(item_id, via_api_key) for item_id in ids]}


def _still_there(item_id: str, fingerprint: Optional[str]) -> bool:
    try:
        return library.item_exists(item_id, fingerprint)
    except Exception:
        logger.debug("library.favorite_check_failed: %s", item_id, exc_info = True)
        return True


@router.patch("/items")
def patch_item(body: ItemPatch, current_subject: str = Depends(get_current_subject)) -> dict:
    guard = library.starring(body.id) if body.favorite else contextlib.nullcontext()
    try:
        with guard, library.overlay_write():
            fingerprint = library.fingerprint(body.id)
            move = "folderId" in body.model_fields_set
            if (fingerprint is None and library.path_derived(body.id)) or (
                move and not library.item_exists(body.id)
            ):
                raise HTTPException(status_code = 404, detail = "Item not found")
            try:
                for item_id in library.overlay_ids(body.id):
                    library_db.update_entry(
                        item_id,
                        name = body.name.strip() if body.name else None,
                        favorite = body.favorite,
                        folder_id = body.folderId,
                        move = move,
                        fingerprint = fingerprint
                        if item_id == body.id
                        else library.fingerprint(item_id),
                    )
            except KeyError:
                raise HTTPException(status_code = 404, detail = "Folder not found")
    except LookupError:
        raise HTTPException(status_code = 404, detail = "Item not found")
    return {"ok": True}


@router.get("/items/prompt")
def get_item_prompt(
    id: str = Query(max_length = 4096), current_subject: str = Depends(get_current_subject)
) -> dict:
    """The whole prompt of a picture, video or clip; the listing shortens it."""
    try:
        return {"prompt": library.item_prompt(id)}
    except LookupError:
        raise HTTPException(status_code = 404, detail = "Item not found")


@router.post("/items/opened")
def mark_item_opened(body: ItemRef, current_subject: str = Depends(get_current_subject)) -> dict:
    # Mark only present items, so a late open leaves no row for a later same-path file.
    if not library.mark_opened(body.id):
        raise HTTPException(status_code = 404, detail = "Item not found")
    return {"ok": True}


@router.post("/items/delete")
async def delete_item(
    body: ItemDelete,
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
) -> dict:
    try:
        removed = await run_in_threadpool(library.delete_item, body.id, body.fingerprint)
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc))
    except library.DeleteIncomplete as exc:
        raise HTTPException(status_code = 500, detail = str(exc))
    except library.ItemChanged as exc:
        raise HTTPException(status_code = 409, detail = str(exc))
    except ChatMessageProtectedError as exc:
        raise log_and_http_error(
            exc,
            409,
            safe_curated_detail(exc),
            event = "library.delete_protected",
            log = logger,
        ) from exc
    except OSError as exc:
        raise _file_error(exc, "library.delete_failed", "Could not delete the file.") from exc
    if not removed:
        raise HTTPException(status_code = 404, detail = "Item not found")
    return {"ok": True, "versions": [_for_caller(item_id, via_api_key) for item_id in removed]}


def _file_error(exc: OSError, event: str, detail: str) -> HTTPException:
    """A file held open by another program (Windows) gets a 409 saying what to do; other errors hide the path."""
    if isinstance(exc, PermissionError):
        logger.info("%s: %s", event, exc)
        return HTTPException(status_code = 409, detail = "The file is in use. Close it and try again.")
    logger.warning("%s: %s", event, exc, exc_info = True)
    return HTTPException(status_code = 500, detail = detail)


@router.post("/items/project")
async def add_item_to_project(
    body: ProjectCopy, current_subject: str = Depends(get_current_subject)
) -> dict:
    """Copy an item's file into a chat project's folder. The Library keeps its item."""
    from core.inference.gallery_projects import ProjectNotFound, copy_into_project
    from storage.studio_db import ProjectWorkspaceUnavailableError

    def _copy() -> dict:
        with library.project_item(body.id) as item:
            copied = copy_into_project(
                item.handle,
                body.projectId,
                item.folder,
                item.project_name,
                # Items in "files" can change after they were added; gallery items cannot.
                new_versions = item.folder == "files",
            )
        library.invalidate_listing()
        return copied

    try:
        result = await run_in_threadpool(_copy)
    except ProjectNotFound:
        raise HTTPException(status_code = 404, detail = "Project not found")
    except LookupError:
        raise HTTPException(status_code = 404, detail = "Item not found")
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code = 400, detail = str(exc))
    except ProjectWorkspaceUnavailableError as exc:
        raise HTTPException(status_code = 503, detail = str(exc)) from exc
    except OSError as exc:
        logger.warning("library.add_to_project_failed: %s", exc)
        raise HTTPException(status_code = 500, detail = "Could not copy the file into the project.")
    return {"already": result["already"]}


def _reveal(path) -> None:
    from utils.paths.file_manager import file_manager_kind
    from utils.paths.path_utils import reveal_in_file_manager

    # A direct call must not open a window nobody sees.
    if file_manager_kind() is None:
        raise HTTPException(status_code = 503, detail = "No file manager is available on this machine")
    try:
        reveal_in_file_manager(path)
    except FileNotFoundError:
        if os.path.exists(path):
            logger.error("library.reveal_failed: %s", path, exc_info = True)
            raise HTTPException(
                status_code = 503, detail = "No file manager is available on this machine"
            )
        raise HTTPException(status_code = 404, detail = "File not found")
    except Exception:
        logger.error("library.reveal_failed: %s", path, exc_info = True)
        raise HTTPException(status_code = 500, detail = "Failed to open file manager")


@router.post("/items/reveal")
async def reveal_item(body: ItemRef, current_subject: str = Depends(get_current_subject)) -> dict:
    """Show the item's file in the OS file manager. The backend host's, so the desktop app's."""
    account_access.require_installation_owner()
    try:
        path = await run_in_threadpool(library.local_path, body.id)
    except LookupError:
        raise HTTPException(status_code = 404, detail = "Item not found")
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc))
    await run_in_threadpool(_reveal, path)
    return {"ok": True}


@router.get("/items/thumbnail")
def get_item_thumbnail(
    request: Request,
    id: str = Query(max_length = 4096),
    current_subject: str = Depends(get_current_subject),
):
    """An image or video item's card picture. The client adds the item's version to the URL, so it
    can cache. The ETag still confirms that copy after the token changes (Vary: Authorization)."""
    id = _from_caller(id)
    try:
        etag, data = library.thumbnail(id, _held_tags(request))
    except LookupError:
        raise HTTPException(status_code = 404, detail = "Item not found")
    except (RuntimeError, OSError) as exc:
        logger.info("library.thumbnail_unavailable: %s", exc)
        raise HTTPException(status_code = 501, detail = "No thumbnail for this item")
    headers = {
        "Cache-Control": "private, max-age=31536000, immutable",
        "ETag": etag,
        "Vary": "Authorization",
        **_NOSNIFF,
    }
    if data is None:
        return Response(status_code = 304, headers = headers)
    return Response(content = data, media_type = "image/webp", headers = headers)


@router.api_route("/items/download", methods = ["GET", "HEAD"])
async def download_item(
    request: Request,
    id: str = Query(max_length = 4096),
    token: Optional[str] = Query(default = None, max_length = 8192),
):
    """An item's file as an attachment. Takes ``?token=`` as well: the desktop app streams it
    straight to disk, and its native save sends no header."""
    id = _from_caller(id)
    await subject_for_header_or_query_token(request, token)
    try:
        item = await run_in_threadpool(library.open_item, id)
    except LookupError:
        raise HTTPException(status_code = 404, detail = "Item not found")
    except ValueError:
        raise HTTPException(status_code = 400, detail = "This item has no file to download")
    ascii_name = item.name.encode("ascii", "replace").decode("ascii").replace('"', "_")
    disposition = f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(item.name)}"
    headers = {"Content-Disposition": disposition, "Cache-Control": "private, no-store", **_NOSNIFF}
    return _send(request, item, "application/octet-stream", headers)


def _send(
    request: Request,
    item,
    media_type: str,
    headers: dict,
    span = None,
) -> Response:
    """Never streams past Content-Length, even if the file grows meanwhile."""
    start, end = span or (0, item.size - 1)
    headers["Content-Length"] = str(end - start + 1)
    status_code = 206 if span else 200
    if request.method.upper() == "HEAD":
        item.close()
        return Response(status_code = status_code, media_type = media_type, headers = headers)

    def read():
        with item:
            item.handle.seek(start)
            remaining = end - start + 1
            while remaining > 0 and (chunk := item.handle.read(min(_CHUNK_BYTES, remaining))):
                remaining -= len(chunk)
                yield chunk

    return StreamingResponse(
        read(),
        status_code = status_code,
        media_type = media_type,
        headers = headers,
        background = BackgroundTask(item.close),
    )


# Signed media links are scoped to one item, with their own secret and domain.
_STREAM_LINK_TTL = 6 * 3600
_STREAM_LINK_SECRET = secrets.token_bytes(32)
_STREAM_LINK_DOMAIN = b"unsloth-library-stream\0"


def _stream_signature(payload: str) -> str:
    return hmac.new(
        _STREAM_LINK_SECRET, _STREAM_LINK_DOMAIN + payload.encode(), hashlib.sha256
    ).hexdigest()


def _sign_stream_id(item_id: str) -> str:
    payload = f"{account_access.media_link_target(item_id)}.{int(time.time()) + _STREAM_LINK_TTL}"
    return f"{payload}.{_stream_signature(payload)}"


def _stream_link_account(token: str, item_id: str):
    parts = token.rsplit(".", 2)
    if len(parts) != 3:
        return None
    target, expires, signature = parts
    # Bytes: compare_digest raises TypeError on a non-ASCII str.
    if not hmac.compare_digest(
        signature.encode(), _stream_signature(f"{target}.{expires}").encode()
    ):
        return None
    if not expires.isdigit() or int(expires) < time.time():
        return None
    return account_access.media_link_account(target, item_id)


def _stream_type(item_id: str) -> Optional[str]:
    """The exact audio/video type an item plays as, else None; LookupError for an upload its account lacks."""
    return _playable(library.item_type(item_id))


class _Unsatisfiable(Exception):
    pass


_RANGE_RE = re.compile(r"\s*bytes\s*=\s*([0-9]*)-([0-9]*)\s*", re.IGNORECASE)


def _byte_range(request: Request, size: int) -> Optional[tuple[int, int]]:
    """Other units, multi-range, malformed or If-Range requests are ignored."""
    match = _RANGE_RE.fullmatch(request.headers.get("range") or "")
    if not match or request.headers.get("if-range") or match.groups() == ("", ""):
        return None
    first, last = match.groups()
    if not first:
        if int(last) == 0 or size == 0:
            raise _Unsatisfiable
        return max(0, size - int(last)), size - 1
    start = int(first)
    if last and int(last) < start:
        return None
    if start >= size:
        raise _Unsatisfiable
    return start, min(int(last) if last else size - 1, size - 1)


@router.get("/items/stream-url")
async def get_item_stream_url(
    id: str = Query(max_length = 4096),
    current_subject: str = Depends(get_current_subject),
    no_credential: bool = Depends(request_admitted_without_credential),
) -> dict:
    """A short-lived link an ``<audio>`` or ``<video>`` element plays an item from, with range
    requests. Relative, so it works behind any proxy the page is served through."""
    id = _from_caller(id)
    if no_credential:
        raise HTTPException(
            status_code = 403,
            detail = "Media links can only be created from the Unsloth UI or with an API key.",
        )
    try:
        content_type = await run_in_threadpool(_stream_type, id)
    except LookupError:
        raise HTTPException(status_code = 404, detail = "Item not found")
    if content_type is None:
        raise HTTPException(status_code = 400, detail = "Only audio and video items can be streamed")
    if not await run_in_threadpool(library.item_exists, id):
        raise HTTPException(status_code = 404, detail = "Item not found")
    query = urlencode({"id": id, "token": _sign_stream_id(id)})
    return {"url": f"/api/library/items/stream?{query}"}


@router.get("/items/peaks")
async def get_item_peaks(
    id: str = Query(max_length = 4096), current_subject: str = Depends(get_current_subject)
) -> dict:
    from core.inference import audio_inputs, audio_peaks

    id = _from_caller(id)

    def _read() -> tuple[list[float], float]:
        if not (_stream_type(id) or "").startswith("audio/"):
            raise LookupError(id)
        with library.open_item(id) as item:
            return audio_peaks.file_outline(item.handle)

    try:
        peaks, seconds = await audio_peaks.limited(_read)
        return {"peaks": peaks, "seconds": seconds}
    except audio_inputs.AudioInputError as exc:
        raise HTTPException(status_code = exc.status, detail = exc.detail) from None
    except (LookupError, ValueError):
        raise HTTPException(status_code = 404, detail = "Item not found")


@router.api_route("/items/stream", methods = ["GET", "HEAD"])
async def stream_item(
    request: Request,
    id: str = Query(max_length = 4096),
    token: str = Query(max_length = 8192),
):
    """An audio or video item, gated by its link rather than the bearer so it can be a plain
    ``src``, and range-capable so it seeks. Opened once in the link's account and read from that
    descriptor, so a sandbox name swapped for a link after the check is never followed."""
    account = _stream_link_account(token, id)
    if account is None:
        raise HTTPException(status_code = 401, detail = "Invalid or expired media link.")

    def _open():
        content_type = _stream_type(id)
        if content_type is None:
            raise LookupError(id)
        return content_type, library.open_item(id)

    try:
        content_type, item = await run_in_threadpool(run_as, account, _open)
    except (LookupError, ValueError):
        raise HTTPException(status_code = 404, detail = "Item not found")
    headers = {"Accept-Ranges": "bytes", "Cache-Control": "private", **_NOSNIFF}
    try:
        requested = _byte_range(request, item.size)
    except _Unsatisfiable:
        item.close()
        return Response(
            status_code = 416, headers = {"Content-Range": f"bytes */{item.size}", **headers}
        )
    if requested is not None:
        headers["Content-Range"] = f"bytes {requested[0]}-{requested[1]}/{item.size}"
    return _send(request, item, content_type, headers, requested)


@router.get("/locations")
async def get_locations(
    current_subject: str = Depends(get_current_subject),
    via_api_key: bool = Depends(authenticated_via_api_key),
) -> dict:
    from hub.utils.host_paths import redact_inventory_host_paths

    # API keys only get redacted references.
    locations = await run_in_threadpool(library.locations)
    return redact_inventory_host_paths({"locations": locations}, via_api_key = via_api_key)


@router.post("/locations/reveal")
async def reveal_location(
    body: LocationRef, current_subject: str = Depends(get_current_subject)
) -> dict:
    account_access.require_installation_owner()
    from pathlib import Path

    entries = {entry["key"]: entry for entry in await run_in_threadpool(library.locations)}
    if body.key not in entries:
        raise HTTPException(status_code = 404, detail = "Unknown location")
    path = Path(entries[body.key]["path"])
    # A missing chosen folder means an absent drive; mkdir would write under the mount point.
    if not entries[body.key]["available"]:
        raise HTTPException(
            status_code = 409,
            detail = f"{path} is not available. Reconnect its drive, or reset the folder.",
        )
    await run_in_threadpool(lambda: path.mkdir(parents = True, exist_ok = True))
    await run_in_threadpool(_reveal, path)
    return {"ok": True}


class LocationMove(BaseModel):
    key: str = Field(max_length = 32)
    path: Optional[str] = Field(default = None, max_length = 4096)


@router.post("/locations/move")
async def move_location(
    body: LocationMove, current_subject: str = Depends(get_current_subject)
) -> dict:
    """Move one kind of file to another folder, files and all. Installation owner only, like the
    other storage settings: other accounts keep their files in their own workspace. `leftBehind`
    names the folder whose files stayed on an unplugged drive when a Reset let go of it."""
    account_access.require_installation_owner()
    try:
        left_behind = await run_in_threadpool(library.move_location, body.key, body.path)
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc))
    except RuntimeError as exc:
        logger.warning("library.move_location_failed: %s", exc)
        raise HTTPException(status_code = 500, detail = str(exc))
    return {
        "locations": await run_in_threadpool(library.locations),
        "leftBehind": left_behind,
    }


def _chunks(stream, name: str):
    total = 0
    while chunk := stream.read(_CHUNK_BYTES):
        total += len(chunk)
        if total > _MAX_UPLOAD_BYTES:
            raise HTTPException(status_code = 413, detail = f"{name} is too large")
        yield chunk


def _base_name(name: Optional[str]) -> str:
    return re.split(r"[\\/]", name or "")[-1][:255] or "Untitled"


@router.post("/uploads")
async def upload_files(
    files: Optional[list[UploadFile]] = File(None),
    nativePathLeases: Optional[list[str]] = Form(None),
    folderId: Optional[str] = Form(None),
    current_subject: str = Depends(get_current_subject),
) -> dict:
    if not files and not nativePathLeases:
        raise HTTPException(status_code = 400, detail = "No files were provided.")
    if folderId and library_db.get_folder(folderId) is None:
        raise HTTPException(status_code = 404, detail = "Folder not found")

    def _native(read, lease: str):
        try:
            return read(lease)
        except (ValueError, OSError) as exc:
            logger.info("library.native_drop_refused: %s", exc)
            raise HTTPException(
                status_code = 400, detail = "The dropped file could not be read. Drop it again."
            ) from exc

    def _check_native(lease: str) -> None:
        name, size = _native(library.check_native_upload, lease)
        if size > _MAX_UPLOAD_BYTES:
            raise HTTPException(status_code = 413, detail = f"{name} is too large")

    consumed: list[str] = []

    def _save_native(lease: str) -> dict:
        name, content_type, handle = _native(library.open_native_upload, lease)
        consumed.append(lease)
        with handle:
            if os.fstat(handle.fileno()).st_size > _MAX_UPLOAD_BYTES:
                raise HTTPException(status_code = 413, detail = f"{name} is too large")
            return library.save_upload(name, content_type, _chunks(handle, name))

    for lease in nativePathLeases or []:
        await run_in_threadpool(_check_native, lease)

    records = []
    try:
        for upload in files or []:
            name = _base_name(upload.filename)
            records.append(
                await run_in_threadpool(
                    library.save_upload,
                    name,
                    library.upload_content_type(name, upload.content_type),
                    _chunks(upload.file, name),
                )
            )
        for lease in nativePathLeases or []:
            records.append(await run_in_threadpool(_save_native, lease))
        ids = [f"upload:{record['id']}" for record in records]
        if folderId:
            for item_id in ids:
                library_db.update_entry(item_id, folder_id = folderId, move = True)
    except BaseException as exc:
        # All or nothing, so retries never duplicate; spent grants return, else a retry is refused.
        for record in records:
            await run_in_threadpool(library.delete_item, f"upload:{record['id']}")
        _release_leases(consumed)
        if isinstance(exc, KeyError):
            raise HTTPException(status_code = 404, detail = "Folder not found") from exc
        raise
    return {"ids": ids}


def _release_leases(leases: list[str]) -> None:
    from utils.native_path_leases import release_native_path_lease
    for lease in leases:
        try:
            release_native_path_lease(lease)
        except ValueError:
            logger.debug("library.native_lease_release_failed", exc_info = True)


@router.get("/uploads/{upload_id}/file")
def get_upload_file(upload_id: str, current_subject: str = Depends(get_current_subject)):
    record = library_db.get_upload(upload_id)
    path = library.upload_path(upload_id)
    if record is None or path is None or not path.is_file():
        raise HTTPException(status_code = 404, detail = "File not found")
    content_type = _inline_type(record["contentType"])
    # A note is saved through another URL, so the browser must revalidate.
    headers = {"Cache-Control": "private, no-cache", **_NOSNIFF}
    if content_type:
        return FileResponse(path, media_type = content_type, headers = headers)
    return FileResponse(
        path,
        media_type = "application/octet-stream",
        filename = library.safe_file_name(record["name"]),
        headers = headers,
    )


@router.put("/uploads/{upload_id}/text")
def put_upload_text(
    upload_id: str,
    body: TextContent,
    current_subject: str = Depends(get_current_subject),
) -> dict:
    try:
        written = library.write_upload_text(upload_id, body.text, body.encoding)
    except UnicodeEncodeError:
        raise HTTPException(status_code = 400, detail = "The note has characters it cannot hold.")
    except OSError as exc:
        raise _file_error(exc, "library.note_save_failed", "Could not save the note.") from exc
    if not written:
        raise HTTPException(status_code = 404, detail = "File not found")
    return {"ok": True}


@router.post("/folders")
def create_folder(body: FolderCreate, current_subject: str = Depends(get_current_subject)) -> dict:
    try:
        return library_db.create_folder(body.name.strip(), body.parentId)
    except KeyError:
        raise HTTPException(status_code = 404, detail = "Parent folder not found")


@router.patch("/folders/{folder_id}")
def patch_folder(
    folder_id: str,
    body: FolderPatch,
    current_subject: str = Depends(get_current_subject),
) -> dict:
    try:
        folder = library_db.update_folder(
            folder_id,
            name = body.name.strip() if body.name else None,
            parent_id = body.parentId,
            move = "parentId" in body.model_fields_set,
        )
    except KeyError:
        raise HTTPException(status_code = 404, detail = "Parent folder not found")
    except ValueError as exc:
        raise HTTPException(status_code = 400, detail = str(exc))
    if folder is None:
        raise HTTPException(status_code = 404, detail = "Folder not found")
    return folder


@router.delete("/folders/{folder_id}")
def delete_folder(folder_id: str, current_subject: str = Depends(get_current_subject)) -> dict:
    if not library_db.delete_folder(folder_id):
        raise HTTPException(status_code = 404, detail = "Folder not found")
    return {"ok": True}
