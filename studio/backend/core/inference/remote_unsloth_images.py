# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Images drawn on another computer running Unsloth, through its queue: the only route that can stop one job."""

from __future__ import annotations

import asyncio
import io
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional

import httpx

from core.inference import remote_unsloth
from core.inference.external_provider import _native_server_path
from loggers import get_logger

logger = get_logger(__name__)

NO_IMAGE_MODEL = "no_image_model"
OTHER_ACCOUNT = "other_account"
NOT_SHARED = "not_shared"

_PROBLEM_TEXT = {
    remote_unsloth.PEER_UNREACHABLE: remote_unsloth._PROBLEM_TEXT[remote_unsloth.PEER_UNREACHABLE],
    remote_unsloth.PEER_UNSUPPORTED: "It did not answer as an Unsloth that shares images. Check its address, or "
    "update Unsloth there.",
    remote_unsloth.PEER_REFUSED_KEY: "It refused this connection's API key. Images need a Full access key from it.",
    NO_IMAGE_MODEL: "No image model is loaded there. Load one on its Images page, then it can be used here.",
    OTHER_ACCOUNT: "Another account there is using the image model.",
    NOT_SHARED: "It has a model loaded that the owner of this connection does not share.",
}

_IMAGES = "/api/inference/images"
_PROBE_TIMEOUT = httpx.Timeout(4.0, connect = 2.5)
_CALL_TIMEOUT = httpx.Timeout(10.0, connect = 5.0)
_TRANSFER_TIMEOUT = httpx.Timeout(120.0, connect = 5.0)
_READING_TTL_S = 5.0
_LIST_WAIT_S = 0.4
_POLL_S = 0.5
_PREVIEW_WATCH_S = 3.0
_LOST_AFTER_S = 30.0
_STOP_WAIT_S = 60.0
_STOP_UNHEARD_S = 10.0
_STOP_LATER_S = 600.0
_PICTURE_MAX_BYTES = 128 * 1024 * 1024
_PREVIEW_MAX_CHARS = 2 * 1024 * 1024
_PREVIEW_KINDS = ("data:image/jpeg;base64,", "data:image/png;base64,")
_MAYBE_THERE = " If it finished the image, it is in its gallery."
_UNCONFIRMED_STOP = "It did not confirm the stop, so it may still be drawing." + _MAYBE_THERE
_ID_RE = re.compile(r"[A-Za-z0-9_-]{1,128}")


class RemoteImageError(RuntimeError):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


def problem_text(problem: str) -> str:
    return _PROBLEM_TEXT.get(problem, problem)


def model_id(status: Mapping[str, Any]) -> str:
    from core.inference.model_ids import display_model_name, public_model_id

    name = status.get("display_repo_id") or status.get("repo_id") or ""
    checkpoint = str(status.get("gguf_filename") or "").replace("\\", "/").rpartition("/")[2]
    base = public_model_id(name) or _model_label(display_model_name(name))
    return base + (f":{checkpoint}" if checkpoint else "")


def _model_label(name: Optional[str]) -> str:
    return re.sub(r"-GGUF$", "", name or "Image model", flags = re.IGNORECASE)


def describe_model(status: Mapping[str, Any], steps: int, guidance: float) -> dict[str, Any]:
    from core.inference.diffusion_conditioning import default_txt2img_size
    from core.inference.model_ids import display_model_name
    from hub.utils.gguf import extract_quant_token

    name = status.get("display_repo_id") or status.get("repo_id") or ""
    label = _model_label(display_model_name(name))
    filename = status.get("gguf_filename") if status.get("model_kind") == "gguf" else None
    quant = status.get("gguf_variant") or (extract_quant_token(filename) if filename else None)
    width, height = default_txt2img_size(status) or (1024, 1024)
    return {
        "id": model_id(status),
        "label": f"{label} {quant}" if quant else label,
        "family": status.get("family"),
        "workflows": list(status.get("workflows") or ["txt2img"]),
        "defaults": {"steps": steps, "guidance": guidance, "width": width, "height": height},
        "conditioning": status.get("conditioning"),
        "max_images": 32,
        "supports_negative_prompt": status.get("supports_negative_prompt") is not False,
        "negative_prompt_min_guidance": status.get("negative_prompt_min_guidance"),
        "supports_guidance": status.get("supports_guidance") is not False,
        "supports_inpaint_only_masked": bool(status.get("supports_inpaint_only_masked")),
        "prompt_hint": status.get("prompt_hint"),
    }


def repo_of(model_id: str) -> str:
    return model_id.partition(":")[0]


@dataclass(frozen = True)
class Reading:
    problem: Optional[str] = None
    model: Optional[Any] = None


async def read_peer(http: httpx.AsyncClient, base_url: str, headers: dict) -> Reading:
    from models.inference import RemoteImageModel

    try:
        response = await remote_unsloth._peer_request(
            http,
            "GET",
            remote_unsloth.handshake_url(base_url),
            headers = headers,
            params = {"images": "true"},
            timeout = _PROBE_TIMEOUT,
        )
        if response.status_code in (401, 403):
            return Reading(remote_unsloth.PEER_REFUSED_KEY)
        if response.status_code >= 500:
            return Reading(remote_unsloth.PEER_UNREACHABLE)
        body = response.json() if response.status_code == 200 else None
    except (httpx.HTTPError, httpx.InvalidURL):
        return Reading(remote_unsloth.PEER_UNREACHABLE)
    except ValueError:
        return Reading(remote_unsloth.PEER_UNSUPPORTED)
    images = body.get("images") if isinstance(body, dict) else None
    if (
        not isinstance(images, dict)
        or remote_unsloth.handshake_problem(body) == remote_unsloth.PEER_UNSUPPORTED
    ):
        return Reading(remote_unsloth.PEER_UNSUPPORTED)
    if images.get("model") is None:
        return Reading(OTHER_ACCOUNT if images.get("problem") == OTHER_ACCOUNT else NO_IMAGE_MODEL)
    try:
        return Reading(model = RemoteImageModel.model_validate(images["model"]))
    except ValueError:
        return Reading(remote_unsloth.PEER_UNSUPPORTED)


_readings: dict[tuple, tuple[float, Reading]] = {}
_in_flight: dict[tuple, asyncio.Task] = {}


async def read_all(
    peers: Mapping[tuple, Callable[[], tuple[str, dict]]], client: Callable[[], httpx.AsyncClient]
) -> dict[tuple, Optional[Reading]]:
    now = time.monotonic()
    loop = asyncio.get_running_loop()
    for key in [k for k, (at, _) in _readings.items() if now - at > 60.0]:
        _readings.pop(key, None)

    async def read(key: tuple, target: Callable[[], tuple[str, dict]]) -> None:
        try:
            base_url, headers = await asyncio.to_thread(target)
            reading = await read_peer(client(), base_url, headers)
        except ValueError as exc:
            reading = Reading(str(exc))
        except Exception as exc:  # noqa: BLE001 -- one bad connection must not empty the list
            logger.debug("remote_images.read_failed: %s", type(exc).__name__)
            reading = Reading(remote_unsloth.PEER_UNREACHABLE)
        finally:
            if _in_flight.get(key) is asyncio.current_task():
                _in_flight.pop(key, None)
        _readings[key] = (time.monotonic(), reading)

    waiting = []
    for key, target in peers.items():
        if key in _readings and now - _readings[key][0] < _READING_TTL_S:
            continue
        task = _in_flight.get(key)
        if task is None or task.done() or task.get_loop() is not loop:
            task = _in_flight[key] = loop.create_task(read(key, target))
        waiting.append(task)
    if waiting:
        await asyncio.wait(waiting, timeout = _LIST_WAIT_S)
    return {key: _readings[key][1] if key in _readings else None for key in peers}


@dataclass(frozen = True)
class Picture:
    id: str
    image: Any = field(repr = False)
    recipe: dict[str, Any] = field(repr = False)


@dataclass(frozen = True)
class Outcome:
    """``kept``: the ids there of the pictures that are saved here."""

    kept: list[str]
    error: Optional[RemoteImageError] = None


class NotSaved(Exception):
    def __init__(self, kept: list[str], made: int):
        super().__init__(f"{len(kept)} of {made} images were saved")
        self.kept, self.made = kept, made


_LOCAL_ONLY_FIELDS = frozenset(
    {
        "provider_id",
        "model",
        "connection_options",
        "source_image_id",
        "saved_prompt",
        "source_image",
        "temporary_chat",
        "unfinished",
        "snapback",
        "xy",
        "draft",
    }
)


def peer_body(request: Any) -> dict[str, Any]:
    body = request.model_dump(mode = "json", exclude_none = True, exclude_unset = True)
    return {k: v for k, v in body.items() if k not in _LOCAL_ONLY_FIELDS}


_RECIPE_FIELDS = (
    "enhanced_prompt",
    "prompt_enhancement",
    "negative_prompt",
    "steps",
    "guidance",
    "seed",
    "batch_seed",
    "batch_index",
    "batch_size",
    "generation_seconds",
    "generation_count",
    "warmup_render",
    "engine",
    "transformer_quant",
    "text_encoder_quant",
    "speed_mode",
    "baked_loras",
    "loras",
    "controlnet",
    "controlnet_guidance",
    "workflow",
    "strength",
    "upscale",
    "upscale_model",
    "hires_scale",
    "hires_denoise",
    "hires_steps",
    "hires_upscaler",
    "hires_guidance",
    "hires_base_width",
    "hires_base_height",
    "reference_image_count",
    "reference_resolution",
    "localized_edit",
    "sampler",
    "schedule_type",
    "prompt_weighting",
    "clip_skip",
    "cfg_rescale",
    "variation_seed",
    "variation_strength",
    "cfg_interval_end",
    "shift",
    "base_shift",
    "max_shift",
    "embeddings",
    "mask_blur",
    "inpaint_only_masked",
    "inpaint_padding",
    "detailer",
)


def _readable_here(key: str, value: Any) -> bool:
    from pydantic import ValidationError

    from models.inference import GalleryImage

    try:
        GalleryImage.__pydantic_validator__.validate_assignment(
            GalleryImage.model_construct(), key, value
        )
    except ValidationError:
        return False
    return True


def kept_recipe(recipe: Mapping[str, Any]) -> dict[str, Any]:
    # A newer Unsloth may record a field another way; one such field would hide the picture from the gallery here.
    kept = {
        key: recipe[key]
        for key in _RECIPE_FIELDS
        if recipe.get(key) is not None and _readable_here(key, recipe[key])
    }
    # The name only: a local model's file can carry that computer's folders.
    filename = str(recipe.get("gguf_filename") or "").replace("\\", "/").rpartition("/")[2]
    return {**kept, "gguf_filename": filename} if filename else kept


def _read_picture(data: bytes) -> Optional[tuple[Any, dict[str, Any]]]:
    """Decoded here, so a damaged one costs only itself and stays in the gallery there."""
    from PIL import Image

    from core.inference.image_gallery import _META_KEY, _parse_meta

    try:
        # PNG only: Pillow hands some other formats, such as EPS, to an outside program.
        with Image.open(io.BytesIO(data), formats = ("PNG",)) as image:
            recipe = _parse_meta(image.info.get(_META_KEY))
            image.load()
    except Exception:  # noqa: BLE001 -- not a picture this can read
        return None
    return (image, recipe) if recipe is not None else None


def _error_reason(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        body = None
    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, dict):
        error = detail.get("error")
        detail = detail.get("message") or (
            error.get("message") if isinstance(error, dict) else None
        )
    if isinstance(detail, list):
        detail = "; ".join(
            str(item["msg"]) for item in detail if isinstance(item, dict) and item.get("msg")
        )
    if isinstance(detail, str) and detail.strip():
        return " ".join(detail.split())[:500]
    return f"It answered with an error (HTTP {response.status_code})."


def _number(value: Any, low: float, high: float) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        return None
    return min(high, max(low, value))


def _clean_progress(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, Any] = {
        "step": int(_number(raw.get("step"), 0, 10_000) or 0),
        "total_steps": int(_number(raw.get("total_steps"), 0, 10_000) or 0),
        "fraction": float(_number(raw.get("fraction"), 0.0, 1.0) or 0.0),
        "eta_seconds": _number(raw.get("eta_seconds"), 0.0, 1e7),
        "preview_seq": int(_number(raw.get("preview_seq"), 0, 2**53) or 0),
    }
    if raw.get("phase") in ("enhance", "encode", "denoise", "decode"):
        out["phase"] = raw["phase"]
    preview = raw.get("preview")
    if (
        isinstance(preview, str)
        and preview.startswith(_PREVIEW_KINDS)
        and len(preview) <= _PREVIEW_MAX_CHARS
    ):
        out["preview"] = preview
    return out


_background: set = set()


def _detach(coro) -> asyncio.Task:
    task = asyncio.get_running_loop().create_task(coro)
    _background.add(task)
    task.add_done_callback(_background.discard)
    return task


class RemoteImageRun:
    def __init__(
        self,
        http: httpx.AsyncClient,
        base_url: str,
        headers: dict,
        *,
        name: str,
        model: str,
        body: dict[str, Any],
        keep: Callable[[Picture], None],
        fit_size: bool = False,
    ):
        """``keep`` saves one picture here. It runs in a thread, one at a time, while the next one is fetched."""
        self.name = name
        self.progress: dict[str, Any] = {}
        self._http, self._base_url, self._headers = http, base_url, headers
        self._model, self._body, self._fit_size = model, body, fit_size
        self._keep = keep
        self._stop = asyncio.Event()
        self._stop_at = 0.0
        self._preview_until = 0.0
        self._sending: Optional[asyncio.Future] = None

    def stop(self) -> None:
        self._stop_at = self._stop_at or time.monotonic()
        self._stop.set()

    def watch_preview(self) -> None:
        self._preview_until = time.monotonic() + _PREVIEW_WATCH_S

    async def run(self) -> Outcome:
        try:
            await self._check_model()
            self._sending = asyncio.ensure_future(self._send())
            job_id = await asyncio.shield(self._sending)
            job = await self._follow(job_id)
            made = self._ids(job.get("image_ids"))
            kept = await self._bring_home(made)
            if job["status"] != "done":
                return Outcome(kept, self._end_reason(job))
            left = len(made) - len(kept)
            return Outcome(kept, self._left_there(left, len(made)) if left else None)
        except asyncio.CancelledError:
            _detach(self._abandon())
            raise
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            logger.warning("remote_images.transport_failed: %s", type(exc).__name__)
            reason = problem_text(remote_unsloth.PEER_UNREACHABLE)
            if self._sending is not None and self._sending.done():
                reason += _MAYBE_THERE
            raise self._error(502, reason) from exc

    def _left_there(self, left: int, made: int) -> RemoteImageError:
        what = "The image" if made == 1 else f"{left} of {made} images"
        return self._error(
            502,
            f"{what} could not be copied. Look in the gallery on that computer: nothing was deleted.",
        )

    def discard(self, image_ids: Iterable[str]) -> None:
        """Deletes them there: call only once they are saved here."""
        _detach(self._delete(list(image_ids)))

    def _error(self, status_code: int, reason: str) -> RemoteImageError:
        return RemoteImageError(status_code, f"{self.name}: {reason}")

    async def _call(
        self,
        method: str,
        path: str,
        *,
        timeout: Any = _CALL_TIMEOUT,
        **kwargs: Any,
    ) -> httpx.Response:
        return await remote_unsloth._peer_request(
            self._http,
            method,
            _native_server_path(self._base_url, _IMAGES + path),
            headers = self._headers,
            timeout = timeout,
            **kwargs,
        )

    async def _check_model(self) -> None:
        reading = await read_peer(self._http, self._base_url, self._headers)
        if reading.problem is not None:
            status_code = 409 if reading.problem in (NO_IMAGE_MODEL, OTHER_ACCOUNT) else 502
            raise self._error(status_code, problem_text(reading.problem))
        if reading.model.id != self._model:
            raise self._error(
                409, f"It now has {reading.model.label} loaded. Pick that model, then try again."
            )
        if self._fit_size and {"width", "height"} & self._body.keys():
            from core.inference.generate_image_tool import _snap_size
            limits = {
                "family": reading.model.family,
                "conditioning": reading.model.conditioning.model_dump(),
            }
            self._body["width"], self._body["height"] = _snap_size(self._body, limits)

    async def _send(self) -> str:
        content = await asyncio.to_thread(lambda: json.dumps(self._body).encode("utf-8"))
        # Uploading the images takes a while; the model checked before it may be gone by now.
        response = await self._call(
            "POST",
            "/queue",
            content = content,
            params = {"expect_model": self._model},
            timeout = _TRANSFER_TIMEOUT,
        )
        if response.status_code == 401:
            raise self._error(502, problem_text(remote_unsloth.PEER_REFUSED_KEY))
        if response.status_code != 200:
            refused = 400 <= response.status_code < 500
            raise self._error(400 if refused else 502, _error_reason(response))
        try:
            return self._ids([response.json()["id"]])[0]
        except (ValueError, KeyError, TypeError, IndexError):
            raise self._error(502, problem_text(remote_unsloth.PEER_UNSUPPORTED)) from None

    async def _job(self, job_id: str) -> Optional[dict]:
        response = await self._call("GET", "/queue")
        if response.status_code in (401, 403):
            reason = problem_text(remote_unsloth.PEER_REFUSED_KEY)
            raise self._error(502, reason + _MAYBE_THERE)
        response.raise_for_status()
        try:
            jobs = response.json()["jobs"]
            return next((job for job in jobs if job["id"] == job_id), None)
        except (ValueError, KeyError, TypeError) as exc:
            raise httpx.DecodingError("unreadable queue") from exc

    async def _cancel(self, job_id: str) -> bool:
        """Whether it was heard; the queue tells what became of the job."""
        try:
            path = f"/queue/{job_id}/cancel"
            return (await self._call("POST", path, timeout = _PROBE_TIMEOUT)).status_code < 500
        except httpx.HTTPError:
            return False

    async def _cancel_later(self, job_id: str) -> None:
        until = time.monotonic() + _STOP_LATER_S
        while not await self._cancel(job_id) and time.monotonic() < until:
            await asyncio.sleep(2.0)

    async def _follow(self, job_id: str) -> dict:
        seen_at = time.monotonic()
        asked_at: Optional[float] = None
        cancelled = False
        while True:
            now = time.monotonic()
            if self._stop.is_set() and not cancelled:
                asked_at = asked_at or now
                cancelled = await self._cancel(job_id)
                if not cancelled and time.monotonic() - self._stop_at >= _STOP_UNHEARD_S:
                    _detach(self._cancel_later(job_id))
                    raise self._error(502, _UNCONFIRMED_STOP)
            if asked_at is not None and now - asked_at > _STOP_WAIT_S:
                raise self._error(502, _UNCONFIRMED_STOP)
            try:
                job = await self._job(job_id)
            except httpx.HTTPError:
                if now - seen_at > _LOST_AFTER_S:
                    raise
            else:
                seen_at = time.monotonic()
                if job is None:
                    raise self._error(
                        502,
                        "It stopped before finishing this image. Check that Unsloth is still running there.",
                    )
                if job.get("status") in ("done", "failed", "cancelled"):
                    return job
                if job.get("status") == "running":
                    await self._read_progress()
                else:
                    self.progress = {
                        "phase": "waiting",
                        "message": f"Waiting for {self.name}…",
                    }
            if self._stop.is_set():
                await asyncio.sleep(_POLL_S)
                continue
            try:
                await asyncio.wait_for(self._stop.wait(), _POLL_S)
            except asyncio.TimeoutError:
                pass

    async def _read_progress(self) -> None:
        params = {"preview": "true"} if time.monotonic() < self._preview_until else None
        try:
            response = await self._call("GET", "/generate-progress", params = params)
            raw = response.json() if response.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            return
        self.progress = _clean_progress(raw)

    @staticmethod
    def _ids(raw: Any) -> list[str]:
        return [i for i in raw or [] if isinstance(i, str) and _ID_RE.fullmatch(i)][:64]

    def _end_reason(self, job: dict) -> RemoteImageError:
        from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG

        if self._stop.is_set():
            return RemoteImageError(409, DIFFUSION_CANCELLED_MSG)
        if job["status"] == "cancelled":
            return self._error(409, "This image was stopped there.")
        reason = job.get("error")
        reason = " ".join(reason.split())[:500] if isinstance(reason, str) else ""
        return self._error(502, reason or "Image generation failed there.")

    async def _picture(self, image_id: str) -> Picture:
        data = None
        async with remote_unsloth._peer_stream(
            self._http,
            "GET",
            _native_server_path(self._base_url, f"{_IMAGES}/gallery/{image_id}/file"),
            headers = self._headers,
            timeout = _TRANSFER_TIMEOUT,
        ) as response:
            if response.status_code == 200:
                data = await remote_unsloth._read_capped(response, _PICTURE_MAX_BYTES)
        read = await asyncio.to_thread(_read_picture, data) if data is not None else None
        if read is None:
            raise self._error(502, "The finished image could not be copied from it.")
        return Picture(image_id, *read)

    async def _bring_home(self, image_ids: list[str]) -> list[str]:
        kept: list[str] = []
        saving: Optional[asyncio.Task] = None

        async def save(picture: Picture) -> None:
            try:
                await asyncio.to_thread(self._keep, picture)
            except Exception as exc:
                raise NotSaved(kept, len(image_ids)) from exc
            kept.append(picture.id)

        for image_id in image_ids:
            try:
                picture = await self._picture(image_id)
            except (RemoteImageError, httpx.HTTPError) as exc:
                logger.info("remote_images.copy_failed: %s", type(exc).__name__)
                continue
            # A batch of 32 large pictures is 1.8 GB, so never more than these two are held.
            if saving is not None:
                await saving
            saving = asyncio.create_task(save(picture))
            del picture
        if saving is not None:
            await saving
        return kept

    async def _delete(self, image_ids: Iterable[str]) -> None:
        for image_id in image_ids:
            try:
                (await self._call("DELETE", f"/gallery/{image_id}")).raise_for_status()
            except httpx.HTTPError as exc:
                logger.info("remote_images.left_behind: %s", type(exc).__name__)

    async def _abandon(self) -> None:
        if self._sending is None:
            return
        self.stop()
        try:
            job = await self._follow(await self._sending)
            await self._delete(self._ids(job.get("image_ids")))
        except (RemoteImageError, httpx.HTTPError, httpx.InvalidURL) as exc:
            logger.info("remote_images.abandon_failed: %s", type(exc).__name__)
