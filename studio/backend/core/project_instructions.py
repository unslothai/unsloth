# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A project's instructions as the model gets them: typed or read from a file in the project folder, with the project's variables filled in."""

from __future__ import annotations

import os
import re
from pathlib import Path, PurePosixPath
from typing import Optional

from core.agents_md import _read, project_folder

# Same cap as AGENTS.md: instructions ride along with every request.
MAX_INSTRUCTIONS_FILE_BYTES = 32 * 1024
MAX_INSTRUCTIONS_FILE_PATH = 1024
TRUNCATED_NOTE = "\n[Instructions file truncated at 32 KiB]"
# Only the project's own names: {{$date}}, {{$time}}, {{$now}} and anything else are left for the next pass or kept as typed.
_PROJECT_VARIABLE = re.compile(r"{{\s*\$?(project_name|project_dir)\s*}}")


def normalize_instructions_file(value: Optional[str]) -> Optional[str]:
    """The saved form of a file path relative to the project folder; None clears it. Raises ValueError for any other path."""
    if value is None:
        return None
    text = value.strip().replace("\\", "/")
    if not text:
        return None
    if len(text) > MAX_INSTRUCTIONS_FILE_PATH:
        raise ValueError("The instructions file path is too long.")
    if "\x00" in text:
        raise ValueError("The instructions file path is not valid.")
    path = PurePosixPath(text)
    # A drive letter or a leading slash would name a file outside the project folder.
    if path.is_absolute() or re.match(r"^[A-Za-z]:", text):
        raise ValueError(
            "Give the instructions file relative to the project folder, such as instructions.md."
        )
    parts = [part for part in path.parts if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise ValueError("The instructions file must be inside the project folder.")
    return "/".join(parts)


def _inside(path: str, folder: str) -> bool:
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


def read_instructions_file(project: Optional[dict]) -> tuple[Optional[str], Optional[str]]:
    """(text, None) when the project's instructions file reads; (None, reason) when it is set but cannot be used; (None, None) when none is set."""
    if not project or project.get("archived"):
        return None, None
    try:
        relative = normalize_instructions_file(project.get("instructionsFile"))
    except ValueError as exc:
        return None, str(exc)
    if relative is None:
        return None, None
    folder = project_folder(project)
    if folder is None:
        return None, "This project has no folder to read the instructions file from."
    path = folder.joinpath(*relative.split("/"))
    folder_real = os.path.realpath(folder)
    parent_real = os.path.realpath(path.parent)
    # A linked directory on the way must not lead out of the project folder.
    if not _inside(parent_real, folder_real):
        return None, f"{relative} is outside the project folder."
    if not path.is_file():
        return None, f"{relative} was not found in the project folder."
    # _read refuses links, hard links and non-regular files under confine.
    raw = _read(path, confine = Path(parent_real), limit = MAX_INSTRUCTIONS_FILE_BYTES)
    truncated = len(raw) > MAX_INSTRUCTIONS_FILE_BYTES
    text = raw[:MAX_INSTRUCTIONS_FILE_BYTES].decode("utf-8", errors = "ignore").strip()
    if not text:
        return None, f"{relative} could not be read or is empty."
    return (text + TRUNCATED_NOTE if truncated else text), None


def fill_project_variables(text: str, project: Optional[dict]) -> str:
    """Replace {{$project_name}} and {{$project_dir}} (the $ is optional); a value the project lacks keeps its placeholder."""
    if not text or not project:
        return text
    folder = project_folder(project)
    values = {
        "project_name": str(project.get("name") or "") or None,
        "project_dir": str(folder) if folder is not None else None,
    }

    def replace(match: re.Match) -> str:
        value = values.get(match.group(1))
        return value if value is not None else match.group(0)

    return _PROJECT_VARIABLE.sub(replace, text)


def project_instructions_text(project: Optional[dict]) -> str:
    """The file's text when one is set and readable, else the typed instructions; project variables filled in."""
    if not project or project.get("archived"):
        return ""
    text, _reason = read_instructions_file(project)
    if text is None:
        text = (project.get("instructions") or "").strip()
    return fill_project_variables(text, project)
