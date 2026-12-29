# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""``generate_image``: images saved to the Unsloth Studio gallery and returned inline when small."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional

from fastmcp import Context
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from pydantic import BaseModel, ConfigDict, Field

from studio_mcp import loading
from studio_mcp.caller import Caller, current_caller
from studio_mcp.forward import forward
from studio_mcp.inputs import (
    SKIP_BLANK,
    SKIP_BLANK_IMAGES,
    ImageInput,
    OptionalImageInput,
    data_url,
    resolve_image,
    sniff_image,
)
from studio_mcp.media import (
    INLINE_CAP,
    ReturnMedia,
    image_content,
    image_gallery_path,
    media_result,
    public_url,
    resource_link,
    signed_url,
)
from studio_mcp.outputs import ImageItem, ImageResult
from studio_mcp.tools import WRITES, integer, number, opt_text, present, route_json
from studio_mcp.tools.status import LORAS_ROUTE, loaded_loras

MAX_REQUEST_IMAGE_BYTES = 128 * 1024 * 1024 * 3 // 4


def _progress_poll(caller: Caller):
    async def poll():
        progress = await route_json("GET", "/api/inference/images/generate-progress", caller = caller)
        if not isinstance(progress, dict) or not progress.get("active"):
            return None
        fraction = number(progress.get("fraction")) or 0.0
        step, total = integer(progress.get("step")), integer(progress.get("total_steps"))
        return fraction, f"Step {step} of {total}" if step is not None and total else "Generating"

    return poll


async def _fetch(caller: Caller, path: str) -> Optional[bytes]:
    response = await forward(caller, "GET", path)
    return response.content if response.status_code == 200 else None


async def _image_contents(
    caller: Caller,
    item: ImageItem,
    return_media: ReturnMedia = "inline",
    preview_px: Optional[int] = None,
) -> list[Any]:
    """inline: the PNG when it must fit the cap, else a WebP thumbnail plus a link; preview: the thumbnail plus a link; link: the link alone. A large original is never fetched."""
    link = resource_link(item.download_url or item.url, f"{item.id}.png", "image/png")
    if return_media == "link":
        return [link]
    small = item.width and item.height and item.width * item.height * 3 <= INLINE_CAP
    if return_media == "inline" and small:
        data = await _fetch(caller, image_gallery_path(item.id))
        if data is not None and len(data) <= INLINE_CAP:
            return [image_content(data, "image/png")]
    thumb = await _fetch(caller, image_gallery_path(item.id, thumb = preview_px or True))
    contents: list[Any] = []
    if thumb is not None and len(thumb) <= INLINE_CAP:
        contents.append(image_content(thumb, sniff_image(thumb) or "image/webp"))
    contents.append(link)
    return contents


async def run_generation(
    caller: Caller,
    ctx: Optional[Context],
    body: dict[str, Any],
    return_media: ReturnMedia = "inline",
    preview_px: Optional[int] = None,
) -> ToolResult:
    generate = route_json(
        "POST",
        "/api/inference/images/generate",
        caller = caller,
        json_body = body,
    )
    payload = await loading.with_progress(ctx, generate, _progress_poll(caller))
    rows = payload.get("images") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ToolError("Unsloth Studio returned no images")
    items, contents = [], []
    for row in rows:
        if not isinstance(row, dict) or not opt_text(row.get("id")):
            continue
        item = ImageItem.from_route(
            row,
            url = public_url(caller, image_gallery_path(row["id"])),
            download_url = await signed_url(caller, "image", row["id"]),
        )
        items.append(item)
        contents.extend(await _image_contents(caller, item, return_media, preview_px))
    return media_result(contents, ImageResult(images = items))


async def _image_fields(
    caller: Caller,
    init_image: Optional[ImageInput],
    mask_image: Optional[ImageInput],
    reference_images: Optional[list[ImageInput]],
    workflow: Optional[str] = None,
    upscale: Optional[float] = None,
) -> dict[str, Any]:
    if init_image is None and (workflow == "reference" or reference_images):
        raise ToolError(
            "Reference needs init_image: pass the hero as init_image plus reference_images."
        )
    if init_image is None and workflow == "edit":
        raise ToolError(
            'workflow="edit" needs init_image: it is the image the instruction changes.'
        )
    if init_image is None and workflow == "outpaint":
        raise ToolError('workflow="outpaint" needs init_image: it is the image to extend.')
    if workflow == "outpaint" and mask_image is None:
        raise ToolError(
            'workflow="outpaint" needs mask_image: white marks the padded border to fill.'
        )
    if upscale is not None and upscale <= 1:
        raise ToolError(
            "upscale must be above 1 (up to 4); for a same-size redraw leave upscale out and set strength."
        )
    if mask_image is not None and init_image is None:
        raise ToolError("mask_image needs init_image: the mask marks what to repaint in it.")
    fields: dict[str, Any] = {}
    total = 0
    for key, image in (("init_image", init_image), ("mask_image", mask_image)):
        if image is not None:
            data, mime = await resolve_image(caller, image)
            total += len(data)
            fields[key] = data_url(data, mime)
    references = []
    for image in reference_images or []:
        data, mime = await resolve_image(caller, image)
        total += len(data)
        references.append(data_url(data, mime))
    if references:
        fields["reference_images"] = references
    if total > MAX_REQUEST_IMAGE_BYTES:
        raise ToolError("The images together are larger than the 96 MiB one request takes")
    return fields


class LoraPick(BaseModel):
    model_config = ConfigDict(extra = "forbid")

    id: str
    weight: Annotated[Optional[float], Field(ge = 0, le = 2)] = None


async def _installed_loras(caller: Caller, picks: list[LoraPick]) -> list[dict[str, Any]]:
    """Installed adapters only: the generate route would download a Hub repo id."""
    installed = {l.id: l for l in loaded_loras(await route_json("GET", LORAS_ROUTE, caller = caller))}
    unknown = [pick.id for pick in picks if pick.id not in installed]
    if unknown:
        available = ", ".join(list(installed)[:24]) or "none for the loaded image model"
        raise ToolError(f"Unknown LoRA {', '.join(unknown)}. Available: {available}.")
    specs = []
    for pick in picks:
        weight = installed[pick.id].weight if pick.weight is None else pick.weight
        specs.append({"id": pick.id, "weight": 1.0 if weight is None else min(2.0, weight)})
    return specs


async def generate_image(
    prompt: str,
    negative_prompt: Optional[str] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    steps: Optional[int] = None,
    guidance: Optional[float] = None,
    seed: Optional[int] = None,
    seeds: Annotated[
        Optional[list[Annotated[int, Field(ge = 0, le = 2**53 - 1)]]],
        Field(
            min_length = 1,
            max_length = 32,
            description = "One seed per image, at most 32: a batch in one call. With prompts, the same length.",
        ),
    ] = None,
    prompts: Annotated[
        Optional[list[str]],
        Field(
            min_length = 1,
            max_length = 32,
            description = "One prompt per image for plain text-to-image, at most 32; prompt is still required.",
        ),
    ] = None,
    batch_size: Optional[int] = None,
    init_image: OptionalImageInput = None,
    mask_image: OptionalImageInput = None,
    reference_images: Annotated[
        Optional[list[ImageInput]], Field(max_length = 9), SKIP_BLANK_IMAGES
    ] = None,
    workflow: Annotated[Optional[Literal["edit", "reference", "outpaint"]], SKIP_BLANK] = None,
    reference_resolution: Annotated[
        Optional[int],
        Field(
            description = "Resolution every input image of an edit or reference is resized to, whatever its own size; "
            "one of studio_status image.reference_resolutions. Lower uses less memory per image and keeps less detail. "
            "An edit with no width and height also renders at this resolution: pass both to keep the output size."
        ),
    ] = None,
    strength: Optional[float] = None,
    upscale: Optional[float] = None,
    loras: Annotated[
        Optional[list[LoraPick]],
        Field(
            max_length = 8,
            description = "LoRA adapters for this image, by an id in studio_status image.loras; weight 0 to 2, "
            "default the adapter's own. Left out, the adapters the model was loaded with stay on.",
        ),
    ] = None,
    allow_oversized: bool = False,
    return_media: Annotated[
        ReturnMedia,
        Field(
            description = 'How each image comes back besides its id and links: "inline" the image when small, '
            'else a preview; "preview" a small preview image only; "link" no image data at all.'
        ),
    ] = "inline",
    preview_px: Annotated[
        Optional[int],
        Field(ge = 32, le = 1024, description = "Long side of a preview image in pixels; default 1024."),
    ] = None,
    ctx: Optional[Context] = None,
) -> ToolResult:
    """Generate or edit images with the image model loaded in Unsloth Studio (<<load_model: load_model(kind="image") first | the user loads one on the Image page>>).
    Each image is saved to the Unsloth Studio Images gallery and returned with its id and URL; images up to 1.5 MiB come back inline, larger ones as a 1024 px preview plus a link.
    Width and height are pixels in multiples of studio_status image.dimension_multiple; left out, the size is 1024x1024 (an edit matches init_image).
    Left out, steps and guidance come from the loaded model's defaults (studio_status image.generation_defaults).
    studio_status image.prompt_hint says how the loaded model reads prompts.
    With ``init_image`` it is img2img (``strength`` above 0 up to 1 sets how much is redrawn; left out, the model's default); add ``mask_image`` to inpaint (white is repainted).
    ``upscale`` above 1 up to 4 enlarges ``init_image`` and lightly redraws it, still guided by the prompt.
    ``workflow`` "edit" follows the prompt as an instruction over init_image and ``reference_images``.
    ``workflow`` "reference" draws a new image from the hero in init_image plus ``reference_images``; it needs init_image.
    ``workflow`` "outpaint" fills a padded init_image under its mask_image; it needs both.
    studio_status image.workflows lists what the loaded model runs, and init_image plus reference_images hold at most image.max_condition_images images.
    If a call with input images runs out of memory, pass fewer of them or a lower ``reference_resolution``.
    ``seeds`` or ``prompts`` (one per image, prompts for plain text-to-image only) make a batch in one call; give both with the same length.
    A refusal on memory grounds can be overridden with ``allow_oversized``.
    Progress is reported while it runs."""
    if upscale is not None and init_image is None:
        raise ToolError("upscale needs init_image: it enlarges that image.")
    caller = current_caller()
    body: dict[str, Any] = {"prompt": prompt}
    body.update(
        await _image_fields(
            caller, init_image, mask_image, reference_images, workflow = workflow, upscale = upscale
        )
    )
    body.update(
        present(
            negative_prompt = negative_prompt,
            width = width,
            height = height,
            steps = steps,
            guidance = guidance,
            seed = seed,
            seeds = seeds,
            prompts = prompts,
            batch_size = batch_size,
            workflow = workflow,
            reference_resolution = reference_resolution,
            strength = strength,
            upscale = upscale,
        )
    )
    if loras:
        body["loras"] = await _installed_loras(caller, loras)
    if allow_oversized:
        body["allow_oversized"] = True
    return await run_generation(caller, ctx, body, return_media, preview_px)


TOOLS = ((generate_image, WRITES, ImageResult.model_json_schema()),)
