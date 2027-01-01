# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What POST /v1/images/edits reads from a request, and which workflow of the loaded model runs it."""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from .generate_image_tool import edit_workflow

# The photo limits of /images/generate: 32 MiB of base64 each, 16 in all, 4096 px per side.
MAX_PHOTOS = 16
MAX_PHOTO_BYTES = 32 * 1024 * 1024 // 4 * 3
_MAX_FORM_FIELDS = 64
# The Images page's own start value. The engines' defaults differ, from 0.6 to 1.
_INPAINT_STRENGTH = 0.8

SEND_TO_EDITS_MSG = (
    "This address makes pictures from text only. Send the photo to /v1/images/edits."
)
CANNOT_EDIT_MSG = (
    "{model} cannot edit photos. Use one that can, for example FLUX.2 klein or Qwen-Image-Edit."
)
CANNOT_EDIT_NATIVE_MSG = (
    "{model} cannot edit photos with stable-diffusion.cpp, the engine that runs it here. Use one "
    "that can, for example FLUX.3 klein or Qwen-Image-Edit."
)
NO_MASK_MSG = "{model} takes no mask. Leave it out and describe the change."
_AS_FILE_MSG = "Send the photo itself, as a file or a data URL."


class EditRequestError(ValueError):
    def __init__(
        self,
        message: str,
        param: Optional[str] = None,
    ):
        super().__init__(message)
        self.param = param


@dataclass(frozen = True)
class Edit:
    photos: tuple[str, ...]
    # White = change, as the engines read it.
    mask: Optional[str] = None

    def refusal(self, pick: Any) -> Optional[str]:
        """Why this model cannot do it, before it is loaded. None also for a family known only then."""
        from core.inference.diffusion_conditioning import conditioning_capabilities
        from core.inference.media_locality import (
            detected_image_family,
            normalized_pick,
            predicted_engine,
        )
        from core.inference.sd_cpp_engine import ENGINE_SD_CPP

        found = normalized_pick(pick)
        fam = detected_image_family(found)
        if fam is None:
            return None
        try:
            engine = predicted_engine(found, fam)
        except ValueError as exc:
            # No engine here can load it; the text says what to load instead.
            return str(exc)
        why = None
        for workflows in engine_workflows(engine, fam):
            about = {
                "workflows": workflows,
                "conditioning": conditioning_capabilities(fam, workflows),
                "engine": engine if engine == ENGINE_SD_CPP else None,
            }
            try:
                generate_kwargs(self, about, pick.model_id)
                return None
            except EditRequestError as exc:
                why = why or str(exc)
        return why


def engine_workflows(engine: str, fam: Any) -> list[list[str]]:
    """What a family can do once this engine has loaded it, and with the engine that may stand in."""
    from core.inference import diffusion_engine_router as router
    from core.inference.diffusion import _family_workflows
    from core.inference.torch_free import torch_absent

    if engine != router.ENGINE_SD_CPP:
        return [_family_workflows(fam)]
    offers = [_native_workflows(fam)]
    if not (
        router.host_runs_gguf_native_only() or torch_absent() or router.native_binary_installed()
    ):
        # The load falls back to PyTorch when the binary cannot be installed.
        offers.append(_family_workflows(fam))
    return offers


def can_edit(engine: str, fam: Any) -> bool:
    return any(edit_workflow(workflows) for workflows in engine_workflows(engine, fam))


def _native_workflows(fam: Any) -> list[str]:
    """What sd.cpp can do with a family at best; the loaded model's status knows the rest."""
    workflows = []
    if fam.edit or (fam.unified_edit and fam.sd_cpp_edit_marker):
        workflows.append("edit")
    if fam.sd_cpp_reference:
        workflows.append("reference")
    if not (fam.edit or fam.layer_count) and (fam.sd_cpp_init_image or fam.img2img_pipeline_class):
        workflows.append("inpaint")
    return workflows


def holds_photo(value: Any, depth: int = 3) -> bool:
    """False for what a client sends when it has none: null, "", [], [""], {"image_url": ""}."""
    if depth and isinstance(value, (dict, list, tuple)):
        inner = value.values() if isinstance(value, dict) else value
        return any(holds_photo(v, depth - 1) for v in inner)
    return bool(value.strip() if isinstance(value, str) else value)


async def read_request(request: Any) -> tuple[dict[str, Any], Edit]:
    """The plain fields, and the photos as base64. Files never reach a path named by the request."""
    kind = (request.headers.get("content-type") or "").lower()
    if not kind.startswith(("multipart/form-data", "application/x-www-form-urlencoded")):
        try:
            fields = await request.json()
        except Exception:  # noqa: BLE001
            fields = None
        if not isinstance(fields, dict):
            raise EditRequestError("Send a form with files (multipart/form-data) or a JSON object.")
        photos = fields.get("images") or fields.get("image") or []
        photos = photos if isinstance(photos, list) else [photos]
        return await _read(fields, photos, fields.get("mask"))
    try:
        form = await request.form(max_files = MAX_PHOTOS + 1, max_fields = _MAX_FORM_FIELDS)
    except Exception:  # noqa: BLE001 - Starlette raises its own HTTPException or a parser error
        raise EditRequestError(
            f"Could not read the form. Send at most {MAX_PHOTOS} photos and one mask."
        ) from None
    try:
        photos = [v for k, v in form.multi_items() if k in ("image", "image[]")]
        # An empty form field is an omitted one; an empty negative_prompt means none.
        fields = {
            k: v
            for k, v in form.items()
            if isinstance(v, str) and (v.strip() or k == "negative_prompt")
        }
        if isinstance(fields.get("loras"), str):
            fields["loras"] = _json_field(fields["loras"], "loras")
        return await _read(fields, photos, form.get("mask"))
    finally:
        # Large uploads wait in temporary files, which must not stay open for the whole render.
        await form.close()


async def _read(fields: Mapping[str, Any], photos: list, mask: Any) -> tuple[dict[str, Any], Edit]:
    photos = [p for p in photos if holds_photo(p)]
    if not photos:
        raise EditRequestError("Send at least one photo as image.", "image")
    if len(photos) > MAX_PHOTOS:
        raise EditRequestError(f"Send at most {MAX_PHOTOS} photos.", "image")
    _refuse_unsupported(fields)
    fields = {k: v for k, v in fields.items() if k not in ("image", "image[]", "images", "mask")}
    encoded = tuple([await _base64_photo(p, "image") for p in photos])
    if not holds_photo(mask):
        return fields, Edit(encoded)
    painted = await asyncio.to_thread(_white_mask, await _base64_photo(mask, "mask"))
    return fields, Edit(encoded, painted)


def _json_field(text: str, name: str) -> Any:
    import json
    try:
        return json.loads(text)
    except ValueError:
        raise EditRequestError(f"{name} must be JSON.", name) from None


def _refuse_unsupported(fields: Mapping[str, Any]) -> None:
    for name in ("init_image", "reference_images", "mask_image"):
        if holds_photo(fields.get(name)):
            raise EditRequestError("Send every photo as image, and the mask as mask.", name)
    if str(fields.get("background") or "").lower() == "transparent":
        raise EditRequestError("A transparent background is not supported.", "background")
    if str(fields.get("output_format") or "").lower() in ("gif", "svg"):
        raise EditRequestError("output_format must be png, jpeg or webp.", "output_format")


async def _base64_photo(value: Any, param: str) -> str:
    if isinstance(value, dict):
        value = None if value.get("file_id") else value.get("image_url")
    if hasattr(value, "read"):
        data = await value.read(MAX_PHOTO_BYTES + 1)
    elif isinstance(value, str) and not value.strip().lower().startswith(("http:", "https:")):
        text = value.strip()
        text = text.partition(",")[2] if text.lower().startswith("data:") else text
        if len(text) > MAX_PHOTO_BYTES // 3 * 4 + 4:
            raise _too_large(param)
        try:
            data = await asyncio.to_thread(base64.b64decode, text)
        except (binascii.Error, ValueError):
            raise EditRequestError(_AS_FILE_MSG, param) from None
    else:
        raise EditRequestError(_AS_FILE_MSG, param)
    if len(data) > MAX_PHOTO_BYTES:
        raise _too_large(param)
    return await asyncio.to_thread(_checked, data, param)


def _too_large(param: str) -> EditRequestError:
    limit = MAX_PHOTO_BYTES // (1024 * 1024)
    return EditRequestError(f"The {param} is too large; the limit is {limit} MB.", param)


def _checked(data: bytes, param: str) -> str:
    """Reads the header only, so a wrong or huge picture is refused before a model is switched."""
    from PIL import Image

    from core.inference.diffusion import refuse_oversized_image, refuse_postscript

    try:
        with Image.open(io.BytesIO(data)) as image:
            size = image.size
    except Exception:  # noqa: BLE001 - PIL raises many kinds; its text names a memory address
        raise EditRequestError(f"The {param} is not a picture Studio can read.", param) from None
    try:
        refuse_postscript(image)
        refuse_oversized_image(*size, 4096, None)
    except ValueError as exc:
        raise EditRequestError(str(exc), param) from None
    return base64.b64encode(data).decode("ascii")


def _white_mask(mask: str) -> str:
    """This API marks the area to change as transparent; Studio's engines read white."""
    from PIL import ImageChops

    from core.inference.diffusion import decode_b64_image

    try:
        alpha = decode_b64_image(mask, mode = "RGBA").getchannel("A")
    except ValueError as exc:
        raise EditRequestError(str(exc), "mask") from None
    if alpha.getextrema()[0] == 255:
        raise EditRequestError(
            "The mask has no transparent part. Make the area to change transparent.", "mask"
        )
    out = io.BytesIO()
    ImageChops.invert(alpha).save(out, format = "PNG", compress_level = 1)
    return base64.b64encode(out.getvalue()).decode("ascii")


def generate_kwargs(edit: Edit, status: Mapping[str, Any], model: str) -> dict[str, Any]:
    from core.inference.diffusion_conditioning import LocalizedEdit

    workflows = status.get("workflows") or ()
    first, others = edit.photos[0], list(edit.photos[1:]) or None
    if edit.mask is None:
        kind = edit_workflow(workflows)
        if kind is None:
            native = status.get("engine") == "sd_cpp"
            message = CANNOT_EDIT_NATIVE_MSG if native else CANNOT_EDIT_MSG
            raise EditRequestError(message.format(model = model), "model")
        return {"workflow": kind, "init_image": first, "reference_images": others}
    conditioning = status.get("conditioning") or {}
    if "edit" in workflows and "mask" in (conditioning.get("localized_edit_modes") or ()):
        localized = LocalizedEdit(mode = "mask", image = edit.mask)
        return {
            "workflow": "edit",
            "init_image": first,
            "reference_images": others,
            "localized_edit": localized,
        }
    if "inpaint" not in workflows:
        raise EditRequestError(NO_MASK_MSG.format(model = model), "mask")
    if others:
        raise EditRequestError(f"{model} takes one photo with a mask.", "image")
    return {"init_image": first, "mask_image": edit.mask, "strength": _INPAINT_STRENGTH}
