# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""API routes for local image-to-3D inference.

The 3D backend is the smallest member of the generation family: one synchronous endpoint
that turns an uploaded image into a GLB mesh, because Stable Fast 3D generates in seconds
where image and video models need the load/generate job queues in inference.py and video.py.
The first call pays a one-time model load (pinned source install plus a gated weight
download); later calls reuse the resident engine. This module is the error boundary: the
backend raises ThreeDError subclasses, and we map them to HTTP here.
"""

from __future__ import annotations

import asyncio
import io
from typing import Any, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile
from pydantic import BaseModel

from auth.authentication import get_current_subject
from hub.dependencies import get_hf_token
from utils.upload_limits import THREE_D_INPUT_IMAGE_MAX_BYTES

router = APIRouter()


class ThreeDDependencyMissing(BaseModel):
    import_name: str
    pip_name: str
    why: str


class ThreeDStatusResponse(BaseModel):
    model: str
    loaded: bool
    device: Optional[str] = None
    missing_dependencies: list[ThreeDDependencyMissing] = []


def _engine() -> Any:
    # Imported per call so a machine without the extras can still serve /three-d/status.
    from core.inference import three_d

    return three_d.get_engine()


@router.get("/three-d/status", response_model = ThreeDStatusResponse)
def three_d_status(current_subject: str = Depends(get_current_subject)) -> ThreeDStatusResponse:
    engine = _engine()
    status = engine.status()
    return ThreeDStatusResponse(
        model = status["model"],
        loaded = status["loaded"],
        device = status["device"],
        missing_dependencies = [
            ThreeDDependencyMissing(
                import_name = entry["import"],
                pip_name = entry["pip"],
                why = entry["why"],
            )
            for entry in status["missing_dependencies"]
        ],
    )


@router.post("/three-d/generate")
async def three_d_generate(
    file: UploadFile = File(...),
    current_subject: str = Depends(get_current_subject),
    hf_token: Optional[str] = Depends(get_hf_token),
) -> Response:
    from core.inference import three_d

    data = await file.read(THREE_D_INPUT_IMAGE_MAX_BYTES + 1)
    if not data:
        raise HTTPException(status_code = 400, detail = "The uploaded image is empty.")
    if len(data) > THREE_D_INPUT_IMAGE_MAX_BYTES:
        limit_mb = THREE_D_INPUT_IMAGE_MAX_BYTES // (1024 * 1024)
        raise HTTPException(
            status_code = 400,
            detail = f"The uploaded image is too large; the limit is {limit_mb} MB.",
        )

    from PIL import Image, UnidentifiedImageError

    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except UnidentifiedImageError:
        raise HTTPException(
            status_code = 400, detail = "The uploaded file is not a readable image."
        ) from None
    except Exception:
        raise HTTPException(
            status_code = 400,
            detail = "The uploaded image could not be decoded. It may be truncated or corrupt.",
        ) from None

    try:
        glb = await asyncio.to_thread(_engine().generate_glb, image, hf_token)
    except three_d.ThreeDSetupError as error:
        raise HTTPException(status_code = 503, detail = error.detail) from error
    except three_d.ThreeDModelAccessError as error:
        raise HTTPException(status_code = 403, detail = error.detail) from error
    except three_d.ThreeDGenerationError as error:
        raise HTTPException(status_code = 422, detail = error.detail) from error

    return Response(
        content = glb,
        media_type = "model/gltf-binary",
        headers = {"Content-Disposition": 'attachment; filename="mesh.glb"'},
    )