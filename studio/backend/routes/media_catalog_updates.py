# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The image and video model updates and starter cards the Images and Video pages merge into their lists."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from auth.authentication import get_current_subject
from core.inference.media_catalog_updates import get_media_catalog, refreshing

router = APIRouter()


@router.get("/media-catalog")
def media_model_updates(current_subject: str = Depends(get_current_subject)) -> dict[str, Any]:
    # Set while a newer list downloads: the page asks again for it.
    return {**get_media_catalog(), "refreshing": refreshing()}
