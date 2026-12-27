# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import re
from typing import Optional

from core.agents_md import project_folder
from core.project_files import ProjectPathError, open_file, relative_parts

MAX_INSTRUCTIONS_FILE_BYTES = 32 * 1024
TRUNCATED_NOTE = "\n[Instructions file truncated at 32 KiB]"
_PROJECT_VARIABLE = re.compile(r"{{\s*\$?(project_name|project_dir)\s*}}")


def normalize_instructions_file(value: Optional[str]) -> Optional[str]:
    text = (value or "").strip()
    if not text:
        return None
    try:
        parts = relative_parts(text)
    except ProjectPathError:
        parts = []
    if not parts or len(text) > 1024 or ":" in text:
        raise ValueError("Use a path inside the project folder, such as docs/instructions.md.")
    return "/".join(parts)


def read_instructions_file(project: dict) -> tuple[Optional[str], Optional[str]]:
    relative = project.get("instructionsFile")
    if not relative or project.get("archived"):
        return None, None
    folder = project_folder(project)
    if folder is None:
        return None, "This project has no folder to read the instructions file from."
    path = folder / relative
    try:
        if path.is_symlink():
            raise ProjectPathError(relative)
        fd, _ = open_file(str(folder), relative)
        with os.fdopen(fd, "rb") as handle:
            if os.fstat(fd).st_nlink > 1:
                raise ProjectPathError(relative)
            raw = handle.read(MAX_INSTRUCTIONS_FILE_BYTES + 1)
        text = raw[:MAX_INSTRUCTIONS_FILE_BYTES].decode("utf-8-sig", errors = "ignore").strip()
    except (OSError, ValueError):
        return None, f"{relative} was not found or cannot be read in the project folder."
    if not text:
        return None, f"{relative} could not be read or is empty."
    if len(raw) > MAX_INSTRUCTIONS_FILE_BYTES:
        text += TRUNCATED_NOTE
    return text, None


def resolve_instructions(project: Optional[dict]) -> tuple[str, bool, Optional[str]]:
    if not project or project.get("archived"):
        return "", False, None
    file_text, error = read_instructions_file(project)
    text = file_text or (project.get("instructions") or "").strip()
    if "{{" in text:
        folder = project_folder(project) if "project_dir" in text else None
        values = {"project_name": project.get("name"), "project_dir": folder}
        text = _PROJECT_VARIABLE.sub(lambda m: str(values[m[1]] or m[0]), text)
    return text, file_text is not None, error


def project_instructions_text(project: Optional[dict]) -> str:
    return resolve_instructions(project)[0]
