# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import copy
import errno
import hashlib
import io
import itertools
import json
import logging
import os
import re
import shutil
import stat
import tempfile
import threading
import unicodedata
import zipfile
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from datetime import date
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Iterable, Optional

import yaml

from utils.account_context import is_owner_context
from utils.paths import studio_root, workspace_root


MAX_SKILL_MD_BYTES = 512 * 1024
# Per skill, expanded: keeps a full catalog of 2,000 skills to tens of MB on the listing route.
MAX_SKILL_METADATA_BYTES = 16 * 1024
MAX_SKILL_FILE_BYTES = 2 * 1024 * 1024
MAX_SKILL_PAGE_CHARS = 8_000
MIN_SKILL_PAGE_CHARS = 64
MAX_SKILL_CATALOG_BYTES = 1_536
LARGE_SKILL_CATALOG_BYTES = 4_096
SKILL_CATALOG_NAMES_PREFIX = "- Also enabled (read_skill for details): "
MAX_SKILL_RESOURCE_PATH_BYTES = 400
MAX_SKILL_PATH_COMPONENTS = 256
MAX_SKILLS_PER_ROOT = 1_000
MAX_SKILL_INSTRUCTIONS_BYTES = 256 * 1024
MAX_SKILL_ARCHIVE_BYTES = 20 * 1024 * 1024
MAX_SKILL_ARCHIVE_FILES = 200
MAX_SKILLS_PER_ARCHIVE = 300
SKILL_FILES_HINT = " Files in this skill: "
MAX_SKILL_FRONTMATTER_PAIRS = 10_000
MAX_SKILL_DESCRIPTION_CHARS = 1024

logger = logging.getLogger(__name__)

_LOCK = threading.RLock()
_OVERRIDES_NAME = "skill-overrides.json"
# dir_fd opens pin reads to the discovered directory; Windows re-walks and checks identity.
_DIR_FD_OPENS = (
    hasattr(os, "O_DIRECTORY") and os.open in os.supports_dir_fd and os.stat in os.supports_dir_fd
)
_SCANDIR_FD = _DIR_FD_OPENS and os.scandir in os.supports_fd
_WINDOWS_RESERVED_STEMS = frozenset(
    {"con", "prn", "aux", "nul", "conin$", "conout$"}
    | {f"com{index}" for index in range(1, 10)}
    | {f"lpt{index}" for index in range(1, 10)}
    | {f"com{index}" for index in "¹²³"}
    | {f"lpt{index}" for index in "¹²³"}
)
_WINDOWS_INVALID_CHARS = frozenset('<>:"|?*')
# Only plain scalars are repaired; a rejected quoted, block, flow, anchored or tagged value is broken.
_FRONTMATTER_KEY = re.compile(r"([a-zA-Z_-]+):[ \t]+(?=[^\s\"'|>&!\[{])(?![-?:]\s)")
MAX_FRONTMATTER_REPAIRS = 16


class _FrontmatterLoader(yaml.SafeLoader):
    # Nested merge keys expand exponentially (2 KB -> billions of pairs): count before PyYAML merges.
    def __init__(self, stream):
        super().__init__(stream)
        self._pairs_left = MAX_SKILL_FRONTMATTER_PAIRS
        self._expanded = {}

    def construct_mapping(
        self,
        node,
        deep = False,
    ):
        if isinstance(node, yaml.MappingNode):
            self.flatten_mapping(node)
            self._pairs_left -= len(node.value)
            if self._pairs_left < 0:
                raise yaml.YAMLError("YAML frontmatter has too many keys.")
        return super().construct_mapping(node, deep = deep)

    def expanded_pairs(self, node):
        # PyYAML 6.0.4 de-duplicates repeated merges, so count on the composed nodes.
        if id(node) in self._expanded:
            return self._expanded[id(node)]
        total = len(node.value)
        for key, value in node.value:
            if key.tag != "tag:yaml.org,2002:merge":
                continue
            for merged in value.value if isinstance(value, yaml.SequenceNode) else (value,):
                if isinstance(merged, yaml.MappingNode):
                    total += self.expanded_pairs(merged)
                if total > MAX_SKILL_FRONTMATTER_PAIRS:
                    raise yaml.YAMLError("YAML merge keys expand too far.")
        self._expanded[id(node)] = total
        return total

    def flatten_mapping(self, node):
        if self.expanded_pairs(node) > MAX_SKILL_FRONTMATTER_PAIRS:
            raise yaml.YAMLError("YAML frontmatter has too many keys.")
        super().flatten_mapping(node)


class SkillError(ValueError):
    pass


class SkillNotFoundError(SkillError):
    pass


class SkillExistsError(SkillError):
    pass


def _normalize_skill_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise SkillError("Skill name must be a non-empty string.")
    normalized = unicodedata.normalize("NFKC", name.strip())
    if (
        len(normalized) > 64
        or normalized != normalized.lower()
        or normalized.startswith("-")
        or normalized.endswith("-")
        or "--" in normalized
        or not all(
            "a" <= character <= "z" or "0" <= character <= "9" or character == "-"
            for character in normalized
        )
    ):
        raise SkillError("Skill name must be 1-64 lowercase letters, numbers, or single hyphens.")
    if normalized.casefold() in _WINDOWS_RESERVED_STEMS:
        raise SkillError("Skill name cannot use a Windows reserved device name.")
    return normalized


def _is_linked_path(path: Path) -> bool:
    try:
        status = os.lstat(path)
    except OSError:
        return False
    attributes = getattr(status, "st_file_attributes", 0)
    reparse_point = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return stat.S_ISLNK(status.st_mode) or bool(reparse_point and attributes & reparse_point)


def _require_unlinked_agent_path(base: Path, *paths: Path) -> None:
    for path in paths:
        if _is_linked_path(path) or (path.exists() and not path.is_dir()):
            raise SkillError("Agent Skills directory is missing or unsafe.")
        try:
            path.relative_to(base)
        except ValueError as exc:
            raise SkillError("Agent Skills directory is missing or unsafe.") from exc


def _agents_base(home: Optional[Path]) -> tuple[Path, Optional[Path]]:
    if home is not None:
        return home, None
    if is_owner_context():
        override = _owner_skills_dir()
        if override is not None:
            return override.parent, Path(override.name)
        return _owner_home(), None
    return workspace_root(), Path(_MANAGED_SKILLS_DIR)


def _agents_ancestors(base: Path, root: Optional[Path]) -> tuple[Path, ...]:
    if root is None:
        return (base / ".agents", base / ".agents" / "skills")
    return (base / root,)


def _agents_root_linked(home: Optional[Path]) -> bool:
    base, root = _agents_base(home)
    try:
        base = base.resolve(strict = True)
    except OSError:
        return False
    return any(_is_linked_path(path) for path in _agents_ancestors(base, root))


def _write_new_skill_manifest(
    base: Path,
    name: str,
    manifest: bytes,
    *,
    root: Optional[Path] = None,
) -> None:
    base = base.resolve(strict = True)
    ancestors = _agents_ancestors(base, root)
    root = ancestors[-1]
    _require_unlinked_agent_path(base, *ancestors)
    root.mkdir(mode = 0o700, parents = True, exist_ok = True)
    _require_unlinked_agent_path(base, *ancestors)

    skill_dir = root / name
    skill_dir.mkdir(mode = 0o700)
    skill_file = skill_dir / "SKILL.md"
    directories = (*ancestors, skill_dir)
    expected = [os.stat(path, follow_symlinks = False) for path in directories]

    def revalidate(descriptor: int) -> None:
        _require_unlinked_agent_path(base, *directories)
        current = [os.stat(path, follow_symlinks = False) for path in directories]
        file_status = os.stat(skill_file, follow_symlinks = False)
        if (
            not all(map(os.path.samestat, expected, current))
            or _is_linked_path(skill_file)
            or not os.path.samestat(file_status, os.fstat(descriptor))
        ):
            raise SkillError("Agent Skill path changed while the manifest was being written.")

    descriptor: Optional[int] = None

    created_status = None
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(skill_file, flags, 0o600)

        created_status = os.fstat(descriptor)
        revalidate(descriptor)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = None
            handle.write(manifest)
            handle.flush()
            os.fsync(handle.fileno())
            revalidate(handle.fileno())
    except Exception:
        # Closed before the cleanup: Windows refuses to unlink a file with an open handle.
        if descriptor is not None:
            os.close(descriptor)
            descriptor = None
        try:
            current = [os.stat(path, follow_symlinks = False) for path in directories]
            if all(map(os.path.samestat, expected, current)):
                # Remove only the manifest this call created; another writer's file stays.
                if created_status is not None and os.path.samestat(
                    os.stat(skill_file, follow_symlinks = False), created_status
                ):
                    skill_file.unlink()
                skill_dir.rmdir()
        except OSError:
            pass
        raise
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _open_within(root: Path, identity, parts: tuple[str, ...]) -> int:
    """Walks per descriptor, so an ancestor swapped for a link cannot redirect the read."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(root, flags | os.O_DIRECTORY)
    try:
        if identity is not None and not os.path.samestat(os.fstat(descriptor), identity):
            raise SkillError("Skill directory changed after it was selected.")
        for index, part in enumerate(parts):
            last = index == len(parts) - 1
            part_flags = flags | (getattr(os, "O_BINARY", 0) if last else os.O_DIRECTORY)
            opened = os.open(part, part_flags, dir_fd = descriptor)
            os.close(descriptor)
            descriptor = opened
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def _read_limited(
    path: Path,
    limit: int,
    *,
    contained_in: Optional[Path] = None,
    identity = None,
) -> bytes:
    descriptor: Optional[int] = None
    try:
        if contained_in is not None and _is_linked_path(path):
            raise SkillError("Skill resources cannot use symbolic links or reparse points.")
        flags = (
            os.O_RDONLY
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        if contained_in is not None and _DIR_FD_OPENS:
            descriptor = _open_within(contained_in, identity, path.relative_to(contained_in).parts)
        else:
            descriptor = os.open(path, flags)
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode):
            raise SkillError(f"{path.name} must be a regular file.")
        if contained_in is not None and not _DIR_FD_OPENS:
            if _is_linked_path(contained_in):
                raise SkillError("Skill resources cannot use symbolic links or reparse points.")
            root_status = os.stat(contained_in, follow_symlinks = False)
            if identity is not None and not os.path.samestat(root_status, identity):
                raise SkillError("Skill directory changed after it was selected.")
            root = contained_in.resolve(strict = True)
            relative = path.relative_to(contained_in)
            current = contained_in
            for part in relative.parts:
                current = current / part
                if _is_linked_path(current):
                    raise SkillError("Skill resources cannot use symbolic links or reparse points.")
            path.resolve(strict = True).relative_to(root)
            current_status = os.stat(path, follow_symlinks = False)
            if not os.path.samestat(status, current_status):
                raise SkillError("Skill resource changed while it was being opened.")
        if status.st_size > limit:
            raise SkillError(f"{path.name} exceeds the {limit // 1024} KB limit.")
        with os.fdopen(descriptor, "rb") as handle:
            descriptor = None
            raw = handle.read(limit + 1)
    except SkillError:
        raise
    except (OSError, ValueError) as exc:
        if isinstance(exc, OSError) and exc.errno == errno.ELOOP:
            raise SkillError(
                "Skill resources cannot use symbolic links or reparse points."
            ) from exc
        raise SkillError(f"Could not read {path.name}.") from exc
    finally:
        if descriptor is not None:
            try:
                os.close(descriptor)
            except OSError:
                pass
    if len(raw) > limit:
        raise SkillError(f"{path.name} exceeds the {limit // 1024} KB limit.")
    return raw


def _quote_frontmatter_value(text: str, line: int) -> Optional[tuple[str, str, str]]:
    lines = text.splitlines(keepends = True)
    match = _FRONTMATTER_KEY.match(lines[line]) if line < len(lines) else None
    if match is None:
        return None
    rest = lines[line][match.end() :]
    value = rest.splitlines()[0]
    ending = rest[len(value) :]
    value = re.sub(r"[ \t]+#.*", "", value).rstrip()
    if not re.search(r":[ \t]", value):
        return None
    quoted = value.replace("\\", "\\\\").replace('"', '\\"')
    lines[line] = f'{lines[line][: match.end()]}"{quoted}"{ending}'
    return "".join(lines), match.group(1), value


def _load_frontmatter(text: str):
    repaired = []
    for _ in range(MAX_FRONTMATTER_REPAIRS):
        try:
            frontmatter = yaml.load(text, Loader = _FrontmatterLoader)
            break
        except (yaml.scanner.ScannerError, yaml.composer.ComposerError) as exc:
            # Agent skill loaders accept unquoted `description: Use when: ...`.
            repair = (
                _quote_frontmatter_value(text, exc.problem_mark.line) if exc.problem_mark else None
            )
            if repair is None:
                raise
            text, key, value = repair
            repaired.append((key, value))
    else:
        frontmatter = yaml.load(text, Loader = _FrontmatterLoader)
    # A line that only looked top-level, such as one inside a flow mapping, would not read back.
    if repaired and (
        not isinstance(frontmatter, dict)
        or any(frontmatter.get(key) != value for key, value in repaired)
    ):
        raise yaml.YAMLError("Repaired frontmatter does not read back as written.")
    return frontmatter


def _split_skill_markdown(raw: bytes) -> tuple[dict, str]:
    if len(raw) > MAX_SKILL_MD_BYTES:
        raise SkillError("SKILL.md exceeds the 512 KB limit.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise SkillError("SKILL.md must be UTF-8 text.") from exc
    lines = text.splitlines(keepends = True)
    if not lines or lines[0].strip() != "---":
        raise SkillError("SKILL.md must start with YAML frontmatter.")
    # Exact match: an indented `---` inside a block scalar is YAML content, not the closer.
    closing = next(
        (index for index, line in enumerate(lines[1:], 1) if line.rstrip() == "---"), None
    )
    if closing is None:
        raise SkillError("SKILL.md YAML frontmatter is not closed.")
    try:
        frontmatter = _load_frontmatter("".join(lines[1:closing]))
    except (
        yaml.YAMLError,
        AttributeError,
        IndexError,
        KeyError,
        OverflowError,
        RecursionError,
        ValueError,
    ) as exc:
        raise SkillError("SKILL.md contains invalid YAML frontmatter.") from exc
    if not isinstance(frontmatter, dict):
        raise SkillError("SKILL.md frontmatter must be a mapping.")
    return frontmatter, "".join(lines[closing + 1 :])


def _readable_metadata(metadata) -> Optional[dict[str, str]]:
    if not isinstance(metadata, dict):
        return None
    plain = {}
    for key, value in metadata.items():
        if isinstance(value, bool):
            value = str(value).lower()
        elif isinstance(value, (int, float, date)):
            value = str(value)
        if isinstance(key, str) and isinstance(value, str):
            plain[key] = value
    return plain or None


def _parse_skill_markdown(
    raw: bytes,
    parent_name: Optional[str] = None,
    *,
    default_name: Optional[str] = None,
) -> dict:
    frontmatter, _ = _split_skill_markdown(raw)

    name = _normalize_skill_name(frontmatter.get("name") or parent_name or default_name)
    if parent_name is not None and name != parent_name:
        raise SkillError(f"Skill name '{name}' must match its parent directory '{parent_name}'.")
    description = frontmatter.get("description")
    if not isinstance(description, str) or not description.strip():
        raise SkillError("Skill description must be 1-1024 characters.")
    description = description.strip()[:MAX_SKILL_DESCRIPTION_CHARS].rstrip()

    compatibility = frontmatter.get("compatibility")
    if compatibility is not None and (
        not isinstance(compatibility, str) or not compatibility or len(compatibility) > 500
    ):
        raise SkillError("Skill compatibility must be 1-500 characters when provided.")
    metadata = _readable_metadata(frontmatter.get("metadata"))
    # Aliases let a small file expand on serialisation; bound the expanded size.
    if (
        metadata is not None
        and sum(len(k) + len(v) for k, v in metadata.items()) > MAX_SKILL_METADATA_BYTES
    ):
        raise SkillError("Skill metadata exceeds the 16 KB limit.")
    allowed_tools = frontmatter.get("allowed-tools")
    if isinstance(allowed_tools, list) and all(isinstance(tool, str) for tool in allowed_tools):
        allowed_tools = " ".join(allowed_tools)
    if allowed_tools is not None and (
        not isinstance(allowed_tools, str) or len(allowed_tools) > 1024
    ):
        raise SkillError(
            "Skill allowed-tools must be a space-separated string of at most 1024 characters."
        )
    license_value = frontmatter.get("license")
    if license_value is not None and (
        not isinstance(license_value, str) or len(license_value) > 1024
    ):
        raise SkillError("Skill license must be a string of at most 1024 characters.")
    # Claude Code extensions: an unreadable value falls back to the default.
    flags = {}
    for key in ("user-invocable", "disable-model-invocation"):
        value = frontmatter.get(key)
        if isinstance(value, str):
            value = {"true": True, "false": False}.get(value.strip().lower())
        if isinstance(value, bool):
            flags[key.replace("-", "_")] = value

    parsed = {
        "name": name,
        "description": description,
        **({"license": license_value} if license_value is not None else {}),
        **({"compatibility": compatibility} if compatibility is not None else {}),
        **({"metadata": metadata} if metadata is not None else {}),
        **({"allowed_tools": allowed_tools} if allowed_tools is not None else {}),
        **flags,
    }
    try:
        json.dumps(parsed, ensure_ascii = False).encode("utf-8")
    except UnicodeEncodeError as exc:
        raise SkillError("Skill fields must contain valid Unicode.") from exc
    return parsed


# Memoizes the pure parse only: output may depend on raw bytes and parent_name alone.
_PARSE_CACHE: OrderedDict[tuple[bytes, Optional[str]], dict] = OrderedDict()
_PARSE_CACHE_MAX = 1024
_PARSE_LOCK = threading.Lock()


def _parse_skill_markdown_cached(raw: bytes, parent_name: Optional[str]) -> dict:
    key = (hashlib.sha256(raw).digest(), parent_name)
    with _PARSE_LOCK:
        parsed = _PARSE_CACHE.get(key)
        if parsed is not None:
            _PARSE_CACHE.move_to_end(key)
            return copy.deepcopy(parsed)
    parsed = _parse_skill_markdown(raw, parent_name)
    with _PARSE_LOCK:
        _PARSE_CACHE[key] = copy.deepcopy(parsed)
        while len(_PARSE_CACHE) > _PARSE_CACHE_MAX:
            _PARSE_CACHE.popitem(last = False)
    return parsed


def _validate_skill_dir(skill_dir: Path) -> tuple[dict, Path]:
    """A link is followed once here, not by later reads."""
    target = skill_dir
    if _is_linked_path(skill_dir):
        try:
            target = skill_dir.resolve(strict = True)
        except OSError as exc:
            raise SkillError("Skill directory is missing or unsafe.") from exc
    if _is_linked_path(target) or not target.is_dir():
        raise SkillError("Skill directory is missing or unsafe.")
    manifest = target / "SKILL.md"
    if _is_linked_path(manifest) or not manifest.is_file():
        raise SkillError("Skill directory must contain a regular SKILL.md file.")
    metadata = _parse_skill_markdown_cached(
        _read_limited(manifest, MAX_SKILL_MD_BYTES, contained_in = target),
        skill_dir.name,
    )
    return metadata, target


_SCRIPT_SUFFIXES = frozenset(
    {".py", ".sh", ".bash", ".zsh", ".js", ".mjs", ".cjs", ".ts", ".rb", ".pl", ".ps1", ".bat"}
)


def _is_script(path: str) -> bool:
    return PurePosixPath(path).suffix.lower() in _SCRIPT_SUFFIXES


_BUNDLED_ROOT = ("bundled", Path(__file__).with_name("bundled_skills"))
_MANAGED_SKILLS_DIR = "skills"


def _owner_home() -> Path:
    # Seam for tests: the installation owner's home, where ~/.agents and ~/.claude live.
    return Path.home()


def _owner_skills_dir() -> Optional[Path]:
    override = (os.environ.get("UNSLOTH_STUDIO_SKILLS_HOME") or "").strip()
    return Path(override).expanduser() if override else None


def owner_skills_root() -> Path:
    return _owner_skills_dir() or _owner_home() / ".agents" / "skills"


def _agents_display() -> str:
    if not is_owner_context():
        return _MANAGED_SKILLS_DIR
    return str(_owner_skills_dir() or "~/.agents/skills")


def _skill_roots(home: Optional[Path] = None) -> tuple[tuple[str, Path], ...]:
    if home is not None:
        base = home
        return (("agents", base / ".agents" / "skills"), ("claude", base / ".claude" / "skills"))
    if not is_owner_context():
        # Managed accounts read their own workspace plus bundled skills, never the host home.
        return (("agents", workspace_root() / _MANAGED_SKILLS_DIR), _BUNDLED_ROOT)
    base = _owner_home()
    return (
        ("agents", owner_skills_root()),
        ("claude", base / ".claude" / "skills"),
        _BUNDLED_ROOT,
    )


PROJECT_SOURCE = "project"


@dataclass(frozen = True)
class ProjectSkills:
    choices: tuple[tuple[str, bool], ...] = ()
    folder: Optional[str] = None


_PROJECT_SKILLS: ContextVar[Optional[ProjectSkills]] = ContextVar("project_skills", default = None)


def project_skills(project: Optional[dict]) -> Optional[ProjectSkills]:
    if not project:
        return None
    from storage.studio_db import available_project_working_folder

    folder = available_project_working_folder(project) if project.get("folderSkills") else None
    choices = tuple(sorted((project.get("skillChoices") or {}).items()))
    return ProjectSkills(choices, folder) if choices or folder else None


def session_project_skills(session_id: Optional[str]) -> Optional[ProjectSkills]:
    prefix = "project-"
    if not session_id or not session_id.startswith(prefix):
        return None
    from storage.studio_db import get_chat_project

    return project_skills(get_chat_project(session_id[len(prefix) :]))


def current_project_skills() -> Optional[ProjectSkills]:
    return _PROJECT_SKILLS.get()


def set_project_skills(project: Optional[ProjectSkills]) -> None:
    _PROJECT_SKILLS.set(project)


@contextmanager
def project_skills_scope(project: Optional[ProjectSkills]):
    token = _PROJECT_SKILLS.set(project)
    try:
        yield
    finally:
        _PROJECT_SKILLS.reset(token)


def _folder_roots(folder: str) -> tuple[tuple[str, Path], ...]:
    return tuple(
        (PROJECT_SOURCE, Path(folder) / name / "skills") for name in (".agents", ".claude")
    )


def _leaves_folder(path: Path, folder: str) -> bool:
    """The folder may be someone else's repository: no link in it may point at the rest of the disk."""
    try:
        return not path.resolve().is_relative_to(Path(folder).resolve())
    except (OSError, RuntimeError):
        return True


def folder_skills(folder: str) -> list[dict]:
    with project_skills_scope(ProjectSkills(folder = folder)), _LOCK:
        return [record for record, _, _ in _discover(None) if record["source"] == PROJECT_SOURCE]


def _default_enabled(source: str) -> bool:
    # Bundled skills ship disabled so a fresh install does not add skill tools to every chat.
    return source != "bundled"


def _override_path() -> Path:
    # The owner keeps the install-root file; a managed account has its own inside its workspace.
    root = studio_root() if is_owner_context() else workspace_root()
    return root / _OVERRIDES_NAME


def _load_overrides() -> dict[str, bool]:
    # A damaged toggle file counts as empty; the next toggle rewrites it.
    path = _override_path()
    try:
        payload = json.loads(path.read_text(encoding = "utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning("Ignoring unreadable skill overrides at %s: %s", path, exc)
        return {}
    if not isinstance(payload, dict):
        logger.warning("Ignoring skill overrides at %s: not a mapping", path)
        return {}
    overrides: dict[str, bool] = {}
    for name, enabled in payload.items():
        try:
            normalized = _normalize_skill_name(name)
        except SkillError:
            logger.warning("Ignoring skill override for invalid name %r in %s", name, path)
            continue
        if not isinstance(enabled, bool):
            logger.warning("Ignoring non-boolean skill override for %s in %s", normalized, path)
            continue
        overrides[normalized] = enabled
    return overrides


def _save_overrides(overrides: dict[str, bool]) -> None:
    path = _override_path()
    path.parent.mkdir(parents = True, exist_ok = True)
    fd, temporary_name = tempfile.mkstemp(
        prefix = ".skill-overrides-", suffix = ".json", dir = path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding = "utf-8") as handle:
            json.dump(overrides, handle, sort_keys = True, separators = (",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


def _candidate_dirs(root: Path) -> list[Path]:
    try:
        resolved_root = root.expanduser().resolve(strict = True)
        if not resolved_root.is_dir():
            return []
        candidates = sorted(resolved_root.iterdir(), key = lambda path: path.name)
    except (FileNotFoundError, NotADirectoryError):
        return []
    except OSError as exc:
        raise SkillError("Could not scan an Agent Skills directory.") from exc
    visible = []
    for candidate in candidates:
        if candidate.name.startswith("."):
            continue
        try:
            candidate.name.encode("utf-8")
        except UnicodeEncodeError:
            continue
        # Stray files are skipped; links still go through validation so they are reported.
        try:
            if not candidate.is_dir() and not _is_linked_path(candidate):
                continue
        except OSError:
            continue
        visible.append(candidate)
    if len(visible) > MAX_SKILLS_PER_ROOT:
        raise SkillError(f"Agent Skills directory exceeds the {MAX_SKILLS_PER_ROOT}-entry limit.")
    return visible


def _discover(home: Optional[Path]) -> list[tuple[dict, Optional[Path], Optional[os.stat_result]]]:
    overrides = _load_overrides()
    found: list[tuple[dict, Optional[Path], Optional[os.stat_result]]] = []
    selected: dict[str, dict] = {}
    project = _PROJECT_SKILLS.get() if home is None else None
    choices = dict(project.choices) if project else {}
    folder = project.folder if project else None
    roots = _skill_roots(home)
    if folder:
        roots = (*(r for r in _folder_roots(folder) if not _leaves_folder(r[1], folder)), *roots)
    # A linked Agents root makes every skill under it read-only, like a linked entry.
    agents_linked = _agents_root_linked(home)
    for source, root in roots:
        try:
            candidates = _candidate_dirs(root)
        except SkillError as exc:
            # One unreadable or oversized root must not hide the other roots' skills.
            found.append(
                (
                    {
                        "name": source,
                        "description": "",
                        "source": source,
                        "enabled": False,
                        "valid": False,
                        "shadowed": False,
                        "linked": False,
                        "error": str(exc),
                    },
                    None,
                    None,
                )
            )
            continue
        for candidate in candidates:
            base = {
                "name": candidate.name,
                "description": "",
                "source": source,
                "enabled": False,
                "valid": False,
                "shadowed": False,
                "linked": _is_linked_path(candidate) or (source == "agents" and agents_linked),
            }
            try:
                if source == PROJECT_SOURCE and _leaves_folder(candidate, folder):
                    raise SkillError("This skill links to a place outside the project's folder.")
                metadata, skill_dir = _validate_skill_dir(candidate)
                identity = os.stat(skill_dir, follow_symlinks = False)
            except OSError:
                found.append(
                    ({**base, "error": "Skill directory is missing or unsafe."}, None, None)
                )
                continue
            except SkillError as exc:
                found.append(({**base, "error": str(exc)}, None, None))
                continue
            name = metadata["name"]
            if name in selected:
                found.append(
                    (
                        {
                            **base,
                            **metadata,
                            "valid": True,
                            "shadowed": True,
                            "shadowed_by": selected[name]["source"],
                        },
                        None,
                        None,
                    )
                )
                continue
            record = {
                **base,
                **metadata,
                "enabled": choices.get(
                    name,
                    True
                    if source == PROJECT_SOURCE
                    else overrides.get(name, _default_enabled(source)),
                ),
                "valid": True,
            }
            selected[name] = record
            found.append((record, skill_dir, identity))
    return found


def list_skills(*, home: Optional[Path] = None) -> list[dict]:
    with _LOCK:
        return [record for record, _, _ in _discover(home)]


def enabled_skills(*, home: Optional[Path] = None) -> list[dict]:
    return [
        skill
        for skill in list_skills(home = home)
        if skill["valid"] and not skill["shadowed"] and skill["enabled"]
    ]


def _selected_skill(
    name: str, *, home: Optional[Path] = None
) -> tuple[dict, Path, Optional[os.stat_result]]:
    normalized = _normalize_skill_name(name)
    for record, skill_dir, identity in _discover(home):
        if record["valid"] and not record["shadowed"] and record["name"] == normalized:
            return record, skill_dir, identity
    raise SkillNotFoundError(f"Skill '{normalized}' was not found.")


def set_skill_enabled(
    name: str,
    enabled: bool,
    *,
    home: Optional[Path] = None,
) -> dict:
    if not isinstance(enabled, bool):
        raise SkillError("Skill enabled state must be a boolean.")
    with _LOCK:
        record, _, _ = _selected_skill(name, home = home)
        overrides = _load_overrides()
        if enabled == _default_enabled(record["source"]):
            overrides.pop(record["name"], None)
        else:
            overrides[record["name"]] = enabled
        _save_overrides(overrides)
        return {**record, "enabled": enabled}


def set_all_skills_enabled(enabled: Optional[bool], *, home: Optional[Path] = None) -> list[dict]:
    """set listed skills, with None clearing overrides to restore fresh-install defaults."""
    if enabled is not None and not isinstance(enabled, bool):
        raise SkillError("Skill enabled state must be a boolean or null.")
    with _LOCK:
        overrides = {} if enabled is None else _load_overrides()
        if enabled is not None:
            # preserve overrides for skills absent from disk, matching single-skill toggles
            for record, _, _ in _discover(home):
                if not record["valid"] or record["shadowed"]:
                    continue
                if enabled == _default_enabled(record["source"]):
                    overrides.pop(record["name"], None)
                else:
                    overrides[record["name"]] = enabled
        _save_overrides(overrides)
        return [record for record, _, _ in _discover(home)]


def _validate_draft(description: str, instructions: str) -> str:
    if not isinstance(description, str) or not description.strip() or len(description) > 1024:
        raise SkillError("Skill description must be 1-1024 characters.")
    if not isinstance(instructions, str) or not instructions.strip():
        raise SkillError("Skill instructions must be non-empty UTF-8 text.")
    try:
        instruction_bytes = instructions.strip().encode("utf-8")
    except UnicodeEncodeError as exc:
        raise SkillError("Skill instructions must be valid UTF-8 text.") from exc
    if len(instruction_bytes) > MAX_SKILL_INSTRUCTIONS_BYTES:
        raise SkillError("Skill instructions exceed the 256 KB limit.")
    return description.strip()


def _render_manifest(frontmatter: dict, instructions: str) -> bytes:
    dumped = yaml.safe_dump(frontmatter, allow_unicode = True, sort_keys = False)
    return f"---\n{dumped}---\n\n{instructions.strip()}\n".encode("utf-8")


def create_skill(
    name: str,
    description: str,
    instructions: str,
    *,
    home: Optional[Path] = None,
) -> dict:
    normalized = _normalize_skill_name(name)
    description = _validate_draft(description, instructions)
    manifest = _render_manifest({"name": normalized, "description": description}, instructions)
    metadata = _parse_skill_markdown(manifest, normalized)
    return _install_new_skill(normalized, manifest, metadata, home = home)


def _install_new_skill(
    normalized: str,
    manifest: bytes,
    metadata: dict,
    *,
    files = (),
    home: Optional[Path] = None,
) -> dict:
    base, root = _agents_base(home)
    if root is not None:
        # A fresh account's workspace may not exist yet; its own private root is safe to make.
        base.mkdir(mode = 0o700, parents = True, exist_ok = True)
    with _LOCK:
        overrides = _load_overrides()
        had_override = normalized in overrides
        if had_override:
            enabled_overrides = dict(overrides)
            enabled_overrides.pop(normalized)
            try:
                _save_overrides(enabled_overrides)
            except OSError as exc:
                raise SkillError("Could not update skill enable overrides.") from exc

        try:
            try:
                _write_new_skill_manifest(base, normalized, manifest, root = root)
            except FileExistsError as exc:
                raise SkillExistsError(f"Skill '{normalized}' already exists.") from exc
            except OSError as exc:
                raise SkillError(f"Could not create skill '{normalized}'.") from exc
            if files:
                skill_dir = _agents_ancestors(base.resolve(strict = True), root)[-1] / normalized
                flags = (
                    os.O_WRONLY
                    | os.O_CREAT
                    | os.O_EXCL
                    | getattr(os, "O_BINARY", 0)
                    | getattr(os, "O_NOFOLLOW", 0)
                )
                try:
                    for path, content, executable in files:
                        target = skill_dir.joinpath(*path.parts)
                        target.parent.mkdir(mode = 0o700, parents = True, exist_ok = True)
                        mode = 0o700 if executable else 0o600
                        with os.fdopen(os.open(target, flags, mode), "wb") as handle:
                            handle.write(content)
                except OSError as exc:
                    shutil.rmtree(skill_dir, ignore_errors = True)
                    raise SkillError(f"Could not import skill '{normalized}'.") from exc
        except Exception:
            if had_override:
                try:
                    _save_overrides(overrides)
                except OSError:
                    pass
            raise

    # The path as the user would name it, not the resolved host path.
    display = "~/.agents/skills" if home is not None else _agents_display()
    return {
        **metadata,
        "source": "agents",
        "enabled": True,
        "valid": True,
        "shadowed": False,
        "path": f"{display}/{normalized}/SKILL.md",
    }


def _editable_skill(
    name: str, *, home: Optional[Path]
) -> tuple[dict, Path, Optional[os.stat_result]]:
    """A plain, unlinked directory in the Agents root; anything else is read-only."""
    record, skill_dir, identity = _selected_skill(name, home = home)
    if record["source"] != "agents":
        raise SkillError(
            f"Skill '{record['name']}' is not in the Agents folder, so it cannot be changed here."
        )
    base, root = _agents_base(home)
    try:
        base = base.resolve(strict = True)
    except OSError as exc:
        raise SkillError("Agent Skills directory is missing or unsafe.") from exc
    # Same check as create_skill: a linked root would send the write outside it.
    ancestors = _agents_ancestors(base, root)
    _require_unlinked_agent_path(base, *ancestors)
    entry = ancestors[-1] / record["name"]
    if record["linked"] or _is_linked_path(entry) or skill_dir != entry:
        raise SkillError(f"Skill '{record['name']}' is a link, so it cannot be changed here.")
    if identity is not None and not os.path.samestat(
        os.stat(skill_dir, follow_symlinks = False), identity
    ):
        raise SkillError("Skill directory changed after it was selected.")
    return record, skill_dir, identity


def _replace_skill_manifest(skill_dir: Path, manifest: bytes, identity) -> None:
    target = skill_dir / "SKILL.md"
    if _is_linked_path(target):
        raise SkillError("Skill resources cannot use symbolic links or reparse points.")
    fd, temporary = tempfile.mkstemp(prefix = ".SKILL-", suffix = ".md", dir = skill_dir)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(manifest)
            handle.flush()
            os.fsync(handle.fileno())
        if identity is not None and not os.path.samestat(
            os.stat(skill_dir, follow_symlinks = False), identity
        ):
            raise SkillError("Skill directory changed while the manifest was being written.")
        os.replace(temporary, target)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def read_skill_manifest(name: str, *, home: Optional[Path] = None) -> dict:
    with _LOCK:
        record, skill_dir, identity = _selected_skill(name, home = home)
        raw = _read_limited(
            skill_dir / "SKILL.md", MAX_SKILL_MD_BYTES, contained_in = skill_dir, identity = identity
        )
        _, body = _split_skill_markdown(raw)
        display = {
            "agents": _agents_display(),
            "claude": "~/.claude/skills",
            PROJECT_SOURCE: str(skill_dir.parent),
        }.get(record["source"])
        return {
            **record,
            "instructions": body.strip(),
            "markdown": raw.decode("utf-8-sig", errors = "replace"),
            **({"path": f"{display}/{record['name']}/SKILL.md"} if display else {}),
        }


def skill_file(name: str, *, home: Optional[Path] = None) -> tuple[Path, str]:
    with _LOCK:
        record, skill_dir, identity = _selected_skill(name, home = home)
        manifest = skill_dir / "SKILL.md"
        _read_limited(manifest, MAX_SKILL_MD_BYTES, contained_in = skill_dir, identity = identity)
        path = manifest.resolve()
        if path.name != "SKILL.md":
            raise SkillError("This skill's SKILL.md is a link to another file.")
        return path, record["source"]


def update_skill(
    name: str,
    description: str,
    instructions: str,
    *,
    home: Optional[Path] = None,
) -> dict:
    description = _validate_draft(description, instructions)
    with _LOCK:
        record, skill_dir, identity = _editable_skill(name, home = home)
        raw = _read_limited(
            skill_dir / "SKILL.md", MAX_SKILL_MD_BYTES, contained_in = skill_dir, identity = identity
        )
        frontmatter, _ = _split_skill_markdown(raw)
        if description == record["description"]:
            description = frontmatter["description"]
        manifest = _render_manifest(
            {**frontmatter, "name": record["name"], "description": description}, instructions
        )
        metadata = _parse_skill_markdown(manifest, record["name"])
        try:
            _replace_skill_manifest(skill_dir, manifest, identity)
        except OSError as exc:
            raise SkillError(f"Could not save skill '{record['name']}'.") from exc
        return {**record, **metadata}


def delete_skill(name: str, *, home: Optional[Path] = None) -> dict:
    with _LOCK:
        record, skill_dir, _ = _editable_skill(name, home = home)
        try:
            shutil.rmtree(skill_dir)
        except OSError as exc:
            raise SkillError(f"Could not delete skill '{record['name']}'.") from exc
        # A stale disable would otherwise apply to the next skill made by hand under this name.
        overrides = _load_overrides()
        if overrides.pop(record["name"], None) is not None:
            try:
                _save_overrides(overrides)
            except OSError as exc:
                logger.warning(
                    "Deleted skill %s but could not clear its enable override: %s",
                    record["name"],
                    exc,
                )
        return record


def export_skill(name: str, *, home: Optional[Path] = None) -> tuple[str, bytes]:
    """The skill folder as a ZIP under ``<name>/``."""
    with _LOCK:
        record, skill_dir, identity = _selected_skill(name, home = home)
        paths: list[Path] = []

        def unreadable(exc: OSError) -> None:
            raise SkillError("Could not read the skill folder.") from exc

        for directory, folders, files in os.walk(skill_dir, onerror = unreadable):
            folders[:] = sorted(folder for folder in folders if not folder.startswith("."))
            if any(_is_linked_path(Path(directory) / folder) for folder in folders):
                raise SkillError("Skill resources cannot use symbolic links or reparse points.")
            paths.extend(
                Path(directory) / file for file in sorted(files) if not file.startswith(".")
            )
            if len(paths) > MAX_SKILL_ARCHIVE_FILES:
                raise SkillError(f"Skill archive exceeds the {MAX_SKILL_ARCHIVE_FILES}-file limit.")
        output = io.BytesIO()
        total = 0
        seen: set[str] = set()
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in paths:
                relative = _normalize_resource_path(path.relative_to(skill_dir).as_posix())
                # Import refuses case-insensitive duplicates, so export must too.
                key = relative.as_posix().casefold()
                if key in seen:
                    raise SkillError(
                        f"Skill archive contains '{relative.as_posix()}' more than once."
                    )
                seen.add(key)
                content = _read_limited(
                    path, MAX_SKILL_FILE_BYTES, contained_in = skill_dir, identity = identity
                )
                total += len(content)
                if total > MAX_SKILL_ARCHIVE_BYTES:
                    raise SkillError("Skill archive exceeds the 20 MB limit.")
                # Bare ZipInfo keeps 1980 timestamps: reproducible archives.
                info = zipfile.ZipInfo(f"{record['name']}/{relative.as_posix()}")
                info.external_attr = (0o755 if os.stat(path).st_mode & 0o111 else 0o644) << 16
                archive.writestr(info, content, compress_type = zipfile.ZIP_DEFLATED)
        return record["name"], output.getvalue()


def _archive_skill_folders(names: Iterable[str]) -> list[str]:
    folders: list[str] = []
    for name in sorted(names):
        parts = name.split("/")
        if parts[-1] != "SKILL.md" or "__MACOSX" in parts:
            continue
        folders.append(name[: -len("SKILL.md")])
    # Shortest first, so a skill's own nested SKILL.md examples stay part of it.
    roots: list[str] = []
    for folder in sorted(folders, key = len):
        if not any(folder.startswith(root) for root in roots):
            roots.append(folder)
    if not roots:
        raise SkillError("Skill archive must contain a skill folder with a SKILL.md at its top.")
    if len(roots) > MAX_SKILLS_PER_ARCHIVE:
        raise SkillError(f"Skill archive exceeds the {MAX_SKILLS_PER_ARCHIVE}-skill limit.")
    return sorted(roots)


def _read_member(archive: zipfile.ZipFile, info: zipfile.ZipInfo, label: str, limit: int) -> bytes:
    if info.flag_bits & 0x1:
        raise SkillError("Skill archive cannot contain encrypted files.")
    if stat.S_ISLNK(info.external_attr >> 16):
        raise SkillError("Skill archive cannot contain symbolic links.")
    # LZMA/BZIP2 decoders allocate what the member header asks for, before any limit applies.
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise SkillError("Skill archive must use stored or deflated entries.")
    try:
        with archive.open(info) as handle:
            content = handle.read(limit + 1)
    except Exception as exc:
        raise SkillError("Skill archive is damaged.") from exc
    if len(content) > limit:
        raise SkillError(f"{label} exceeds the {limit // 1024} KB limit.")
    return content


def _archive_members(
    archive: zipfile.ZipFile, within: str
) -> dict[str, list[tuple[str, zipfile.ZipInfo]]]:
    members = {}
    for info in archive.infolist():
        name = info.filename.replace("\\", "/")
        if not name.endswith("/"):
            members.setdefault(name, []).append(info)
    if within:
        members = {
            name: infos
            for name, infos in members.items()
            if f"{name.partition('/')[2]}/".startswith(f"{within}/")
        }
    folders = _archive_skill_folders(members)
    grouped: dict[str, list[tuple[str, zipfile.ZipInfo]]] = {folder: [] for folder in folders}
    for name, infos in members.items():
        folder = next((folder for folder in folders if name.startswith(folder)), None)
        if folder is None:
            continue
        relative = name[len(folder) :]
        parts = PurePosixPath(relative).parts
        # ".." survives so the path check refuses it.
        if parts[:1] == ("__MACOSX",) or any(p.startswith(".") and p != ".." for p in parts):
            continue
        grouped[folder].extend((relative, info) for info in infos)
        if len(grouped[folder]) > MAX_SKILL_ARCHIVE_FILES:
            raise SkillError(f"Skill archive exceeds the {MAX_SKILL_ARCHIVE_FILES}-file limit.")
    return grouped


def _open_skill_archive(data: bytes, limit: Optional[int] = None) -> zipfile.ZipFile:
    if len(data) > (limit or MAX_SKILL_ARCHIVE_BYTES):
        raise SkillError("Skill archive exceeds the 20 MB limit.")
    if data.removeprefix(b"\xef\xbb\xbf").startswith(b"---"):
        packed = io.BytesIO()
        with zipfile.ZipFile(packed, "w") as archive:
            archive.writestr("SKILL.md", data)
        data = packed.getvalue()
    try:
        return zipfile.ZipFile(io.BytesIO(data))
    except (zipfile.BadZipFile, NotImplementedError, OSError, ValueError) as exc:
        raise SkillError("Import a ZIP file or a SKILL.md.") from exc


def _folder_label(folder: str) -> str:
    return folder.rstrip("/").rsplit("/", 1)[-1]


def _bundle_metadata(manifest: bytes, folder: str) -> dict:
    return _parse_skill_markdown(manifest, default_name = _folder_label(folder) or None)


def preview_skill_archive(
    data: bytes,
    *,
    within: str = "",
    limit: Optional[int] = None,
    home: Optional[Path] = None,
) -> list[dict]:
    mine = {r["name"] for r in list_skills(home = home) if r["source"] == "agents"}
    found: dict[str, dict] = {}
    with _open_skill_archive(data, limit) as archive:
        for folder, members in _archive_members(archive, within).items():
            manifest = next(info for path, info in members if path == "SKILL.md")
            row = {
                "name": _folder_label(folder) or "SKILL.md",
                "description": "",
                "files": len(members) - 1,
                "scripts": sum(_is_script(path) for path, _ in members),
                "exists": False,
                "error": None,
            }
            try:
                metadata = _bundle_metadata(
                    _read_member(archive, manifest, "SKILL.md", MAX_SKILL_MD_BYTES), folder
                )
                row.update(name = metadata["name"], description = metadata["description"])
                row["exists"] = row["name"] in mine
            except SkillError as exc:
                row["error"] = str(exc)
            found.setdefault(row["name"], row)
    return sorted(found.values(), key = lambda row: row["name"])


def import_skill_archive(
    data: bytes,
    *,
    names: Optional[Iterable[str]] = None,
    replace: bool = False,
    within: str = "",
    limit: Optional[int] = None,
    home: Optional[Path] = None,
) -> dict:
    """Unsafe archives are refused whole; otherwise a bad skill only fails itself."""
    wanted = None if names is None else set(names)
    imported: list[dict] = []
    failed: list[dict] = []
    bundles: list[tuple[dict, bytes, list[tuple[PurePosixPath, bytes, bool]]]] = []
    total = 0
    with _open_skill_archive(data, limit) as archive:
        for folder, members in _archive_members(archive, within).items():
            manifest_info = next(info for path, info in members if path == "SKILL.md")
            manifest = _read_member(archive, manifest_info, "SKILL.md", MAX_SKILL_MD_BYTES)
            metadata = error = None
            try:
                metadata = _bundle_metadata(manifest, folder)
            except SkillError as exc:
                error = {"name": _folder_label(folder) or "SKILL.md", "error": str(exc)}
            if wanted is not None:
                if metadata is None or metadata["name"] not in wanted:
                    continue
                wanted.discard(metadata["name"])
            files: list[tuple[PurePosixPath, bytes, bool]] = []
            seen: set[str] = set()
            for relative, info in members:
                path = _normalize_resource_path(relative)
                key = path.as_posix().casefold()
                if key in seen:
                    raise SkillError(f"Skill archive contains '{path.as_posix()}' more than once.")
                seen.add(key)
                if path.as_posix() == "SKILL.md":
                    content = manifest
                else:
                    cap = MAX_SKILL_MD_BYTES if key == "skill.md" else MAX_SKILL_FILE_BYTES
                    content = _read_member(archive, info, path.as_posix(), cap)
                    files.append((path, content, bool((info.external_attr >> 16) & 0o111)))
                total += len(content)
                if total > MAX_SKILL_ARCHIVE_BYTES:
                    raise SkillError("Skill archive exceeds the 20 MB limit.")
            if error:
                failed.append(error)
            else:
                bundles.append((metadata, manifest, files))
    failed.extend({"name": name, "error": "Not found in the archive."} for name in wanted or ())

    for metadata, manifest, files in bundles:
        name = metadata["name"]
        try:
            install = _replace_skill if replace else _install_new_skill
            imported.append(install(name, manifest, metadata, files = files, home = home))
        except SkillError as exc:
            failed.append({"name": name, "error": str(exc)})
    return {"imported": imported, "failed": sorted(failed, key = lambda row: row["name"])}


def _replace_skill(
    name: str,
    manifest: bytes,
    metadata: dict,
    *,
    files = (),
    home: Optional[Path] = None,
) -> dict:
    with _LOCK:
        entry = _agents_entry(name, home = home)
        if not os.path.lexists(entry):
            return _install_new_skill(name, manifest, metadata, files = files, home = home)
        _require_plain_skill_folder(entry, name)
        overrides = _load_overrides()
        # Hidden, so a scan in between never lists the old copy.
        aside = entry.with_name(f".{name}.{os.urandom(4).hex()}")
        try:
            os.rename(entry, aside)
        except OSError as exc:
            raise SkillError(f"Could not update skill '{name}'.") from exc
        try:
            record = _install_new_skill(name, manifest, metadata, files = files, home = home)
        except Exception:
            shutil.rmtree(entry, ignore_errors = True)
            os.rename(aside, entry)
            raise
        shutil.rmtree(aside, ignore_errors = True)
        if overrides.get(name) is False:
            _save_overrides({**_load_overrides(), name: False})
            record["enabled"] = False
        return record


def _agents_entry(folder: str, *, home: Optional[Path]) -> Path:
    if (
        not isinstance(folder, str)
        or not folder
        or folder.startswith(".")
        or any(character in folder for character in "/\\\0")
        or PureWindowsPath(folder).drive
    ):
        raise SkillNotFoundError("Skill folder was not found.")
    base, root = _agents_base(home)
    try:
        base = base.resolve(strict = True)
    except OSError as exc:
        raise SkillNotFoundError("Skill folder was not found.") from exc
    ancestors = _agents_ancestors(base, root)
    _require_unlinked_agent_path(base, *ancestors)
    return ancestors[-1] / folder


def _require_plain_skill_folder(entry: Path, name: str) -> None:
    if _is_linked_path(entry):
        raise SkillError(f"Skill '{name}' is a link, so it cannot be changed here.")
    manifest = entry / "SKILL.md"
    if not entry.is_dir() or _is_linked_path(manifest) or not manifest.is_file():
        raise SkillError(f"'{name}' has no regular SKILL.md, so it cannot be changed here.")


def read_skill_source(folder: str, *, home: Optional[Path] = None) -> dict:
    with _LOCK:
        entry = _agents_entry(folder, home = home)
        if not os.path.lexists(entry):
            raise SkillNotFoundError(f"Skill '{folder}' was not found.")
        _require_plain_skill_folder(entry, folder)
        raw = _read_limited(entry / "SKILL.md", MAX_SKILL_MD_BYTES, contained_in = entry)
        return {
            "name": folder,
            "content": raw.decode("utf-8-sig", errors = "replace"),
            "path": f"{_agents_display() if home is None else '~/.agents/skills'}/{folder}/SKILL.md",
        }


def save_skill_source(
    folder: str,
    content: str,
    *,
    home: Optional[Path] = None,
) -> dict:
    if not isinstance(content, str):
        raise SkillError("SKILL.md must be text.")
    try:
        manifest = content.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise SkillError("SKILL.md must be UTF-8 text.") from exc
    with _LOCK:
        entry = _agents_entry(folder, home = home)
        if not os.path.lexists(entry):
            raise SkillNotFoundError(f"Skill '{folder}' was not found.")
        _require_plain_skill_folder(entry, folder)
        _parse_skill_markdown(manifest, folder)
        try:
            _replace_skill_manifest(entry, manifest, os.stat(entry, follow_symlinks = False))
        except OSError as exc:
            raise SkillError(f"Could not save skill '{folder}'.") from exc
        return _selected_skill(folder, home = home)[0]


def delete_broken_skill(folder: str, *, home: Optional[Path] = None) -> None:
    with _LOCK:
        entry = _agents_entry(folder, home = home)
        if not os.path.lexists(entry):
            raise SkillNotFoundError(f"Skill '{folder}' was not found.")
        _require_plain_skill_folder(entry, folder)
        try:
            _validate_skill_dir(entry)
        except SkillError:
            pass
        else:
            raise SkillError(f"Skill '{folder}' works; delete it as a normal skill.")
        try:
            shutil.rmtree(entry)
        except OSError as exc:
            raise SkillError(f"Could not delete skill '{folder}'.") from exc


# UP-1: relevance-ranked skill descriptions (lexical match only: a query word must appear in
# the skill's name or description; this is not semantic or translation matching, so a request in
# another language falls back to the existing cheapest-first fill).
_SKILL_QUERY_MAX_CHARS = 2_000
_SKILL_QUERY_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
SKILL_LISTING_HEADER = "Enabled skills you can read with read_skill:"
SKILL_LISTING_FOOTER = "Call read_skill with a name to read a skill."
SKILL_LISTING_MAX_BYTES = 3_000
_SKILL_LISTING_DESC_CHARS = 200


def _skill_query_tokens(query: str) -> list[str]:
    text = (query or "")[:_SKILL_QUERY_MAX_CHARS].casefold()
    return list(dict.fromkeys(_SKILL_QUERY_TOKEN_RE.findall(text)))


def _skill_relevance(skill: dict, query_tokens: list[str]) -> int:
    """Lexical relevance: a query token in the name counts 3, in the description 1."""
    name_tokens = set(_SKILL_QUERY_TOKEN_RE.findall(skill["name"].casefold()))
    desc_tokens = set(_SKILL_QUERY_TOKEN_RE.findall(skill["description"].casefold()))
    return sum(
        3 if token in name_tokens else 1 if token in desc_tokens else 0 for token in query_tokens
    )


def skill_catalog_listing(
    *, home: Optional[Path] = None, limit_bytes: int = SKILL_LISTING_MAX_BYTES
) -> str:
    """One-line list of the skills the model may read in this chat: enabled, in scope and
    model-invocable (same eligibility as the catalog). Used by read_skill with an empty name."""
    rows = [
        skill
        for skill in enabled_skills(home = home)
        if skill.get("disable_model_invocation") is not True and skill_in_scope(skill["name"])
    ]
    lines = [SKILL_LISTING_HEADER]
    used = (
        len(SKILL_LISTING_HEADER.encode("utf-8"))
        + 1
        + len(SKILL_LISTING_FOOTER.encode("utf-8"))
        + 1
    )
    listed = 0
    for skill in rows:
        desc = " ".join(skill["description"].split())
        if len(desc) > _SKILL_LISTING_DESC_CHARS:
            desc = desc[: _SKILL_LISTING_DESC_CHARS - 1].rstrip() + "\u2026"
        line = f"- {skill['name']}: {desc}" if desc else f"- {skill['name']}"
        cost = len(line.encode("utf-8")) + 1
        if used + cost > limit_bytes:
            break
        lines.append(line)
        used += cost
        listed += 1
    if listed < len(rows):
        lines.append(
            f"- {len(rows) - listed} more enabled skills not listed; mention one as @skill-name."
        )
    lines.append(SKILL_LISTING_FOOTER)
    return "\n".join(lines)


def format_skill_catalog(
    skills: Optional[list[dict]] = None,
    *,
    budget: int = MAX_SKILL_CATALOG_BYTES,
    query: Optional[str] = None,
) -> str:
    candidates = [
        skill
        for skill in (enabled_skills() if skills is None else skills)
        if skill.get("disable_model_invocation") is not True
    ]
    names = [skill["name"] for skill in candidates]
    entries = [
        f"- {skill['name']}: {' '.join(skill['description'].split())}" for skill in candidates
    ]

    marker = "- {} more enabled skills not listed; mention one as @skill-name."

    def fit_names(limit: int) -> list[int]:
        fitted: list[int] = []
        size = len(SKILL_CATALOG_NAMES_PREFIX.encode("utf-8")) - 2
        for index, name in enumerate(names):
            cost = 2 + len(name.encode("utf-8"))
            if size + cost <= limit:
                fitted.append(index)
                size += cost
        return fitted

    named = fit_names(budget)
    if len(named) < len(names):
        # Reserve the count marker at each width it could print; the fit is not monotonic.
        widths = range(1, len(str(len(names))) + 1)
        options = [
            fit_names(budget - 1 - len(marker.format("9" * width).encode("utf-8")))
            for width in widths
        ]
        named = max(
            (fit for w, fit in zip(widths, options) if len(str(len(names) - len(fit))) <= w),
            key = len,
        )
    dropped = len(names) - len(named)

    def render(described: set[int]) -> str:
        lines = [entries[i] for i in named if i in described]
        rest = [names[i] for i in named if i not in described]
        if rest:
            lines.append(SKILL_CATALOG_NAMES_PREFIX + ", ".join(rest))
        if dropped:
            # read_skill accepts any enabled name, so the model must know the list is cut.
            lines.append(marker.format(dropped))
        return "\n".join(lines)

    def fits(described: set[int]) -> bool:
        return len(render(described).encode("utf-8")) <= budget

    described = set(named)
    if not fits(described):
        described = set()
        # A description costs its length over the name's names-line entry; cheapest first.
        by_cost = sorted(
            named, key = lambda i: len(entries[i].encode("utf-8")) - len(names[i].encode("utf-8"))
        )
        if query:
            # Relevance first (lexical: a query token in the name or description). Names still
            # come first, so every enabled skill stays listed as #22289 requires; the loop below
            # fills any room left with the cheapest descriptions, as before.
            query_tokens = _skill_query_tokens(query)
            if query_tokens:
                rank = {index: position for position, index in enumerate(by_cost)}
                scores = {i: _skill_relevance(candidates[i], query_tokens) for i in named}
                relevant = sorted(
                    (i for i in named if scores[i] > 0),
                    key = lambda i: (-scores[i], rank[i]),
                )
                for index in relevant:
                    if fits(described | {index}):
                        described.add(index)
        for index in by_cost:
            if index not in described and fits(described | {index}):
                described.add(index)
    return render(described)


def _normalize_resource_path(resource: str) -> PurePosixPath:
    if not isinstance(resource, str):
        raise SkillError("Skill resource path must be a string.")
    # Whitespace can be part of a filename, so it is not trimmed.
    normalized = resource.replace("\\", "/") or "SKILL.md"
    path = PurePosixPath(normalized)
    if (
        normalized.startswith("/")
        or PureWindowsPath(resource).is_absolute()
        or not path.parts
        or len(path.parts) > MAX_SKILL_PATH_COMPONENTS
        or any(part in ("", ".", "..") for part in path.parts)
        or any(PureWindowsPath(part).drive for part in path.parts)
        or any(
            not part.rstrip(" .")
            or part != part.rstrip(" .")
            or any(character in _WINDOWS_INVALID_CHARS or ord(character) < 32 for character in part)
            for part in path.parts
        )
    ):
        raise SkillError("Skill resource path must stay inside the skill directory.")
    # Rejected on every OS: a portable skill cannot carry a name Windows refuses.
    if any(part.split(".", 1)[0].casefold() in _WINDOWS_RESERVED_STEMS for part in path.parts):
        raise SkillError("Skill resource path cannot use a Windows reserved device name.")
    try:
        if len(path.as_posix().encode("utf-8")) > MAX_SKILL_RESOURCE_PATH_BYTES or any(
            len(part.encode("utf-8")) > 255 for part in path.parts
        ):
            raise SkillError("Skill resource path is too long.")
    except UnicodeEncodeError as exc:
        raise SkillError("Skill resource path must contain valid Unicode.") from exc
    return path


def _list_skill_files(
    skill_dir: Path,
    identity,
    limit: int = 20,
    max_chars: int = 1000,
    max_entries: int = 1000,
) -> list[str]:
    """Best-effort names for a not-found hint; never reads content or follows links."""

    def pinned() -> bool:
        return not _is_linked_path(skill_dir) and (
            identity is None
            or os.path.samestat(os.stat(skill_dir, follow_symlinks = False), identity)
        )

    def classify(scan, parts: tuple[str, ...]) -> list[tuple[str, bool]]:
        # Types are read while the scan is open: DT_UNKNOWN entries stat through its descriptor.
        nonlocal max_entries
        listed = []
        for entry in itertools.islice(scan, max_entries):
            max_entries -= 1
            if entry.name.startswith(".") or entry.is_symlink():
                continue
            if os.name == "nt":
                attributes = entry.stat(follow_symlinks = False).st_file_attributes
                if attributes & (stat.FILE_ATTRIBUTE_HIDDEN | stat.FILE_ATTRIBUTE_REPARSE_POINT):
                    continue
            elif not _SCANDIR_FD and _is_linked_path(skill_dir.joinpath(*parts, entry.name)):
                continue
            is_dir = entry.is_dir(follow_symlinks = False)
            if is_dir or entry.is_file(follow_symlinks = False):
                listed.append((entry.name, is_dir))
        return sorted(listed)

    def entries(parts: tuple[str, ...]) -> list[tuple[str, bool]]:
        # Same pinning as resource reads: no-follow descriptors, else per-component link checks.
        if _SCANDIR_FD:
            descriptor = _open_within(skill_dir, identity, parts)
            try:
                with os.scandir(descriptor) as scan:
                    return classify(scan, parts)
            finally:
                os.close(descriptor)
        chain = [skill_dir.joinpath(*parts[: index + 1]) for index in range(len(parts))]

        def unlinked() -> bool:
            return not any(map(_is_linked_path, chain)) and pinned()

        if not unlinked():
            raise SkillError("Skill folder changed while it was listed.")
        with os.scandir(skill_dir.joinpath(*parts)) as scan:
            listed = classify(scan, parts)
        if not unlinked():
            raise SkillError("Skill folder changed while it was listed.")
        return listed

    found: list[str] = []
    pending: list[tuple[str, ...]] = [()]
    try:
        if not pinned():
            return []
        while pending and max_entries > 0:
            parts = pending.pop(0)
            for name, is_dir in entries(parts):
                relative = "/".join((*parts, name))
                try:
                    if _normalize_resource_path(relative).as_posix() != relative:
                        continue
                except SkillError:
                    continue
                if is_dir:
                    pending.append((*parts, name))
                    continue
                if len(found) == limit or sum(map(len, found)) + len(relative) > max_chars:
                    return found + ["..."] if pinned() else []
                found.append(relative)
        # At the entry cap we cannot establish completeness without reading another entry.
        if found and max_entries == 0:
            found.append("...")
        return found if pinned() else []
    except SkillError:
        return []
    except (OSError, ValueError):
        return []


_SKILL_SCOPE: ContextVar[Optional[frozenset[str]]] = ContextVar("skill_scope", default = None)


def set_skill_scope(names: Optional[Iterable[str]]) -> Token:
    return _SKILL_SCOPE.set(None if names is None else frozenset(names))


def reset_skill_scope(token: Token) -> None:
    try:
        _SKILL_SCOPE.reset(token)
    except ValueError:
        # A stream body can end in another context than the one that set the scope.
        _SKILL_SCOPE.set(None)


def skill_in_scope(name: str) -> bool:
    scope = _SKILL_SCOPE.get()
    return scope is None or name in scope


def enabled_skill_folders() -> tuple[str, ...]:
    """An API key or a managed account gets none, as with trusted folders."""
    from core.inference.os_sandbox import overlaps_studio_state
    from utils.account_context import via_api_key_context

    if not is_owner_context() or via_api_key_context():
        return ()
    with _LOCK:
        return tuple(
            str(skill_dir)
            for record, skill_dir, _ in _discover(None)
            if skill_dir is not None
            and record["enabled"]
            and record["source"] != "bundled"
            and skill_in_scope(record["name"])
            and not (record["linked"] and overlaps_studio_state(str(skill_dir)))
        )


_SKILL_FOLDER_PLACEHOLDER = re.compile(r"\$\{CLAUDE_SKILL_DIR\}|\{baseDir\}")
_CODE_SPAN = re.compile(
    r"^(?P<fence>`{3,}|~{3,})[^\n]*\n.*?^(?P=fence)[ \t]*$|`[^`\n]+`", re.M | re.S
)


def _with_skill_folder(content: str, skill_dir: Path, identity) -> str:
    """Small models run a relative script path as written, from the chat's own folder."""
    files = [name for name in _list_skill_files(skill_dir, identity) if name != "SKILL.md"]
    if not files:
        return content
    from core.inference.os_sandbox import trusted_tool_folder_roots

    listing = f"Files in this skill: {', '.join(files)}."
    folder = str(skill_dir)
    if folder not in trusted_tool_folder_roots():
        return f"{listing} Read them with read_skill.\n\n{content}"
    content = _SKILL_FOLDER_PLACEHOLDER.sub(lambda _: folder, content)
    scripts = [name for name in files if _is_script(name)]
    if scripts and not re.search(r"\s", folder):
        script = re.compile(
            r"(?<![\w./\\-])(?:\./)?("
            + "|".join(re.escape(name) for name in sorted(scripts, key = len, reverse = True))
            + r")(?![\w/\\-])"
        )
        content = _CODE_SPAN.sub(
            lambda span: script.sub(lambda m: str(skill_dir.joinpath(m[1])), span[0]), content
        )
    return (
        f"Skill folder: {folder}\n{listing} Read them with read_skill; run scripts by their full "
        f"path.\n\n{content}"
    )


def _read_enabled_skill_text(
    name: str,
    resource: str,
    *,
    home: Optional[Path] = None,
):
    with _LOCK:
        record, skill_dir, identity = _selected_skill(name, home = home)
        if not record["enabled"]:
            raise SkillError(f"Skill '{record['name']}' is disabled.")
        if not skill_in_scope(record["name"]):
            raise SkillError(f"Skill '{record['name']}' is not one of this task's skills.")
        path = _normalize_resource_path(resource)
        try:
            if _is_linked_path(skill_dir):
                raise SkillError("Skill resources cannot use symbolic links or reparse points.")
            if identity is not None and not os.path.samestat(
                os.stat(skill_dir, follow_symlinks = False), identity
            ):
                raise SkillError("Skill directory changed after it was selected.")
            root = skill_dir.resolve(strict = True)
            candidate = skill_dir.joinpath(*path.parts)
            current = skill_dir
            for part in path.parts:
                current = current / part
                if _is_linked_path(current):
                    raise SkillError("Skill resources cannot use symbolic links or reparse points.")
            candidate.resolve(strict = True).relative_to(root)
        except SkillError:
            raise
        except (FileNotFoundError, NotADirectoryError) as exc:
            # Small models retry attachment names or guessed names until shown the real files.
            files = _list_skill_files(skill_dir, identity)
            listing = f"{SKILL_FILES_HINT}{', '.join(files)}." if files else ""
            raise SkillError(
                f"Skill resource '{path.as_posix()}' was not found in the skill's folder. "
                f"Chat attachments are not skill resources.{listing}"
            ) from exc
        except (OSError, ValueError) as exc:
            raise SkillError("Skill resource path must stay inside the skill directory.") from exc
        raw = _read_limited(
            candidate, MAX_SKILL_FILE_BYTES, contained_in = skill_dir, identity = identity
        )
        try:
            content = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise SkillError("Skill resources must be UTF-8 text.") from exc
        if "\x00" in content:
            raise SkillError("Skill resources must be UTF-8 text, not binary data.")
        if path.as_posix() == "SKILL.md":
            content = _with_skill_folder(content, skill_dir, identity)
        return record, path.as_posix(), content


def read_skill_instructions(name: str, *, home: Optional[Path] = None) -> str:
    """One secure snapshot, complete or refused; unlike resource reads this is not a page."""
    _, _, content = _read_enabled_skill_text(name, "SKILL.md", home = home)
    if len(content.encode("utf-8")) > MAX_SKILL_MD_BYTES:
        raise SkillError("Skill manifest exceeds the instruction size limit.")
    return content


def read_skill_resource(
    name: str,
    resource: str = "SKILL.md",
    offset: int = 0,
    *,
    page_chars: int = MAX_SKILL_PAGE_CHARS,
    home: Optional[Path] = None,
) -> str:
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise SkillError("Skill resource offset must be a non-negative integer.")
    if isinstance(page_chars, bool) or not isinstance(page_chars, int) or page_chars <= 0:
        raise SkillError("Skill resource page size must be a positive integer.")
    record, normalized, content = _read_enabled_skill_text(name, resource, home = home)
    if offset > len(content):
        raise SkillError("Skill resource offset is past the end of the file.")
    from core.inference.tools import _between_lines

    end = offset + _between_lines(
        content[offset:], min(page_chars, MAX_SKILL_PAGE_CHARS, len(content) - offset)
    )
    result = (
        f"Skill: {record['name']}\nResource: {normalized}\n"
        f"Characters: {offset}-{end} of {len(content)}\n\n{content[offset:end]}"
    )
    if end < len(content):
        result += (
            "\n\nResource continues. Call read_skill again with "
            f'name="{record["name"]}", resource="{normalized}", offset={end}.'
        )
    return result
