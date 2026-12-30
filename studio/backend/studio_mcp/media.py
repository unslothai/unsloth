# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Links use the address the agent used to reach /mcp, never a forwarded answer: that only knows unsloth-mcp.invalid."""

from __future__ import annotations

import base64
import json
import re
from typing import Any, Literal, Optional, Union
from urllib.parse import parse_qsl, quote, urlsplit

from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from mcp.types import AudioContent, ImageContent, ResourceLink, TextContent

from studio_mcp.caller import Caller
from studio_mcp.forward import forward
from studio_mcp.outputs import ToolOutput

INLINE_CAP = 1536 * 1024
MEDIA_PREFIXES = ("/v1/", "/api/inference/")
THUMB_SIDE = 1024
ReturnMedia = Literal["inline", "preview", "link"]
MCP_LINK_TTL_S = 3600
_TOKEN = re.compile(r"^[A-Za-z0-9_.:-]{1,512}$")
SIGNED_BASES = {
    "image": "/api/inference/images/gallery",
    "audio": "/v1/audio/gallery",
    "video": "/api/inference/video/gallery",
}


def image_content(data: bytes, mime: str) -> ImageContent:
    return ImageContent(type = "image", data = base64.b64encode(data).decode("ascii"), mimeType = mime)


def audio_content(data: bytes, mime: str) -> AudioContent:
    return AudioContent(type = "audio", data = base64.b64encode(data).decode("ascii"), mimeType = mime)


def resource_link(
    url: str,
    name: str,
    mime: Optional[str] = None,
) -> Union[ResourceLink, TextContent]:
    """Origin-relative links come back as text: a ResourceLink cannot hold them."""
    if not urlsplit(url).scheme:
        return TextContent(type = "text", text = f"{name}: {url}")
    return ResourceLink(type = "resource_link", uri = url, name = name, mimeType = mime)


def _base(caller: Caller) -> str:
    """Through cloudflared (plain http here), use the tunnel's scheme."""
    if not caller.public_base:
        return ""
    base = urlsplit(caller.public_base)
    if not base.scheme:
        return base.path.rstrip("/")
    tunnel = getattr(getattr(caller.studio_app, "state", None), "cloudflare_url", None)
    if isinstance(tunnel, str) and tunnel:
        published = urlsplit(tunnel)
        if (
            published.scheme in ("http", "https")
            and published.netloc.lower() == base.netloc.lower()
        ):
            return f"{published.scheme}://{base.netloc}{base.path}"
    return f"{base.scheme}://{base.netloc}{base.path}"


def public_url(caller: Caller, path: str) -> str:
    parts = urlsplit(path)
    if not parts.path.startswith(MEDIA_PREFIXES):
        raise ToolError("Unsloth Studio returned a media link this tool cannot share")
    query = f"?{parts.query}" if parts.query else ""
    return f"{_base(caller)}{parts.path}{query}"


def image_gallery_path(image_id: str, thumb: Union[bool, int] = False) -> str:
    """thumb: WebP long side in pixels (True: 1024)."""
    path = f"/api/inference/images/gallery/{quote(image_id, safe = '')}/file"
    if thumb is False:
        return path
    return f"{path}?thumb={THUMB_SIDE if thumb is True else int(thumb)}"


def audio_gallery_path(clip_id: str) -> str:
    return f"/v1/audio/gallery/{quote(clip_id, safe = '')}/file"


def video_gallery_path(video_id: str, suffix: str = "/file") -> str:
    return f"{SIGNED_BASES['video']}/{quote(video_id, safe = '')}{suffix}"


def video_frame_path(video_id: str) -> str:
    return video_gallery_path(video_id, "/frame")


def voice_path(voice_id: str = "", suffix: str = "") -> str:
    return (
        f"/v1/audio/voices/{quote(voice_id, safe = '')}{suffix}" if voice_id else "/v1/audio/voices"
    )


async def signed_url(caller: Caller, kind: str, media_id: str) -> Optional[str]:
    """Works without the API key for about an hour, for this caller's account only."""
    base = f"{SIGNED_BASES[kind]}/{quote(media_id, safe = '')}"
    params = {"ttl_s": MCP_LINK_TTL_S} if kind == "video" else None
    try:
        response = await forward(caller, "GET", f"{base}/signed-url", params = params)
        url = response.json().get("url") if response.status_code == 200 else None
        token = dict(parse_qsl(urlsplit(url).query)).get("token") if isinstance(url, str) else None
    except Exception:
        return None
    if not isinstance(token, str) or not _TOKEN.match(token):
        return None
    return public_url(caller, f"{base}/file-signed?token={token}")


def media_result(contents: list[Any], output: ToolOutput) -> ToolResult:
    """JSON text first for clients that ignore structuredContent."""
    structured = output.model_dump(mode = "json")
    text = TextContent(
        type = "text", text = json.dumps(structured, ensure_ascii = False, separators = (",", ":"))
    )
    return ToolResult(content = [text, *contents], structured_content = structured)
