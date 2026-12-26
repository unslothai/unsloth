# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Progress of the packages that the first recipe installs."""

from __future__ import annotations

from fastapi import APIRouter

from core.data_recipe import packages

router = APIRouter()


@router.get("/packages")
def packages_status():
    return packages.status()


@router.post("/packages/install")
def install_packages():
    return packages.start()


@router.post("/packages/cancel")
def cancel_packages():
    return packages.cancel()
