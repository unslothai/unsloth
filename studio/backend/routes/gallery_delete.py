# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from types import ModuleType

from fastapi import HTTPException

from core.inference import gallery_flags


def delete_gallery_item(
    gallery: ModuleType, item_id: str, archived_only: bool, missing: str
) -> bool:
    """With archived_only, an item another window took out of the archive stays; False then."""
    if not archived_only:
        deleted = gallery.delete(item_id)
    else:
        directory = gallery.gallery_dir()
        try:
            # Restore takes the same lock. All windows share this process, so a disk without file locks is fine.
            with gallery_flags.exclusive(directory):
                flags = gallery_flags.read_trusted(directory)
                if not gallery_flags.on_shelf(flags, item_id, True):
                    return False
                deleted = gallery.delete(item_id)
        except gallery_flags.FlagsUnavailable as exc:
            raise HTTPException(
                status_code = 503, detail = "Could not check the archive. This file was not deleted."
            ) from exc
    if not deleted:
        raise HTTPException(status_code = 404, detail = missing)
    return True
