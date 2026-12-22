# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Custom model scan folders and the system-folder denylist. One store in storage.studio_db; a local copy drifted before."""

from storage.studio_db import (
    add_scan_folder,
    add_scan_folder_with_status,
    contains_sensitive_path_component,
    is_denied_system_path,
    is_within_any,
    list_scan_folders,
    remove_scan_folder,
)

__all__ = [
    "add_scan_folder",
    "add_scan_folder_with_status",
    "contains_sensitive_path_component",
    "is_denied_system_path",
    "is_within_any",
    "list_scan_folders",
    "remove_scan_folder",
]
