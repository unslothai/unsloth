# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, Iterable, Optional, Sequence

_REF_MAPS = ("files", "optional_files", "tensors", "optional_tensors")
# Licenses, notices, checksums and docs ship beside a GGUF but the runtime never reads them.
_PACKAGING_FILE = re.compile(
    r"(?i)(license|licence|notice|copying|readme|sha256sums|checksums)(\.[a-z0-9]+)?$|.*\.md$"
)


@dataclass(frozen = True)
class SpecPackage:
    id: str
    display_name: str
    precision: str
    repo: str
    target_directory: str
    files: tuple[str, ...]
    strip_prefix: str
    default: bool
    recommended: bool
    # The runtime refuses a directory of several GGUFs, so it is handed this one file.
    primary: str

    @property
    def gguf_files(self) -> tuple[str, ...]:
        return tuple(f for f in self.files if f.lower().endswith(".gguf"))


def spec_packages(spec: Optional[dict]) -> tuple[SpecPackage, ...]:
    """A package with unsafe or misplaced files is dropped."""
    if not isinstance(spec, dict):
        return ()
    source = _gguf_source(spec)
    named = _named_files(source) if source is not None else set()
    defaults = _dict(_dict(spec.get("package_defaults")).get("download"))
    recommended = _dict(spec.get("ui")).get("recommended_package")
    packages = [
        _package(package, defaults, recommended, named)
        for package in _list(spec.get("packages"))
        if isinstance(package, dict) and _is_gguf(package.get("format"))
    ]
    return tuple(p for p in packages if p is not None)


def packages_for_repo(
    packages: Optional[Sequence[SpecPackage]],
    repo_id: str,
    umbrella_repo: str,
    folder: str = "",
) -> tuple[SpecPackage, ...]:
    """Packages without a repo are in umbrella_repo; folder limits the umbrella's."""
    repo = _text(repo_id).lower()
    if not repo:
        return ()
    umbrella = _text(umbrella_repo)
    folder = _text(folder).strip("/")
    return tuple(
        p
        for p in _packages(packages)
        if (p.repo or umbrella).lower() == repo and (not folder or _in_folder(p, folder))
    )


def available(
    packages: Optional[Sequence[SpecPackage]],
    present: Iterable[str],
    folder: str = "",
) -> tuple[SpecPackage, ...]:
    names = _names(present)
    folder = _text(folder).strip("/")
    prefix = folder + "/" if folder else ""
    return _ordered(
        tuple(p for p in _packages(packages) if all(_listed(f, prefix) in names for f in p.files))
    )


def with_new_folders(
    packages: Optional[Sequence[SpecPackage]], present: Iterable[str]
) -> tuple[SpecPackage, ...]:
    known = _packages(packages)
    names = _names(present)
    taken = {p.strip_prefix for p in known}
    ids = {p.id for p in known}
    found = []
    for package in known:
        parent, _sep, leaf = package.strip_prefix.rpartition("/")
        if not parent or leaf not in _local(package.strip_prefix, package.primary):
            continue
        for folder in sorted(
            {n[len(parent) + 1 :].split("/", 1)[0] for n in names if n.startswith(parent + "/")}
        ):
            root = f"{parent}/{folder}"
            files = tuple(
                f"{root}/{_local(package.strip_prefix, f).replace(leaf, folder)}"
                for f in package.files
            )
            if root in taken or not all(f in names for f in files):
                continue
            taken.add(root)
            package_id = package.id.replace(_id_words(leaf), _id_words(folder))
            while package_id in ids:
                # Two packages under one id would share a variant key, and so load each other's files.
                package_id = f"{package_id}_{_id_words(folder)}"
            ids.add(package_id)
            found.append(
                replace(
                    package,
                    id = package_id,
                    display_name = f"{folder} {package.precision.upper()}".strip(),
                    files = files,
                    strip_prefix = root,
                    default = False,
                    recommended = False,
                    primary = files[package.files.index(package.primary)],
                )
            )
    return (*known, *found)


def _id_words(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower())


def variant_keys(packages: Optional[Sequence[SpecPackage]]) -> dict[str, str]:
    items = _packages(packages)
    counts = Counter(p.precision for p in items)
    return {
        p.id: p.precision.upper() if p.precision and counts[p.precision] == 1 else p.id
        for p in items
    }


def _package(
    package: dict, defaults: dict, recommended: Any, named: set[str]
) -> Optional[SpecPackage]:
    package_id = _text(package.get("id"))
    raw = package.get("files")
    strip = package.get("strip_prefix", "")
    if not package_id or not isinstance(raw, list) or not raw:
        return None
    if not all(isinstance(f, str) for f in raw) or not isinstance(strip, str):
        return None
    files = tuple(f.replace("\\", "/") for f in raw)
    strip = strip.replace("\\", "/").strip("/")
    if not all(_safe_path(f) for f in files):
        return None
    files = tuple(f for f in files if not _PACKAGING_FILE.match(f.rsplit("/", 1)[-1]))
    if not files:
        return None
    if strip and not all(f.startswith(strip + "/") for f in files):
        return None

    gguf = [f for f in files if f.lower().endswith(".gguf")]
    # Prefer the GGUF that no model: ref names; otherwise take the first GGUF.
    candidates = [f for f in gguf if _local(strip, f) not in named]
    primary = (candidates or gguf or [""])[0]

    download = {**defaults, **_dict(package.get("download"))}
    return SpecPackage(
        id = package_id,
        display_name = _text(package.get("display_name")) or package_id,
        precision = _text(package.get("precision")).lower(),
        repo = _text(download.get("repo")).strip(),
        target_directory = _text(package.get("target_directory")),
        files = files,
        strip_prefix = strip,
        default = package.get("default") is True,
        recommended = package_id == recommended,
        primary = primary,
    )


def _gguf_source(spec: dict) -> Optional[dict]:
    for source in _list(spec.get("sources")):
        if isinstance(source, dict) and _is_gguf(source.get("format")):
            return source
    return None


def _named_files(source: dict) -> set[str]:
    """Relpaths the source's refs name beside its $gguf file: refs under any other root."""
    gguf_roots = {root for root, value in _dict(source.get("roots")).items() if value == "$gguf"}
    named = set()
    for key in _REF_MAPS:
        for value in _dict(source.get(key)).values():
            ref = value.get("source") if isinstance(value, dict) else value
            root, sep, rel = _text(ref).partition(":")
            if sep and rel and root not in gguf_roots:
                named.add(rel)
    return named


def _safe_path(path: str) -> bool:
    """Rejects empty, '.', '..' and ':' parts; an absolute path starts with an empty part, so it is rejected."""
    return all(part not in ("", ".", "..") and ":" not in part for part in path.split("/"))


def _local(strip: str, repo_path: str) -> str:
    prefix = strip + "/"
    return repo_path[len(prefix) :] if strip and repo_path.startswith(prefix) else repo_path


def _listed(path: str, prefix: str) -> Optional[str]:
    if not prefix:
        return path
    return path[len(prefix) :] if path.startswith(prefix) else None


def _in_folder(package: SpecPackage, folder: str) -> bool:
    first = package.files[0].split("/", 1)[0] if package.files else ""
    return folder.lower() in (package.target_directory.lower(), first.lower())


def _ordered(packages: tuple[SpecPackage, ...]) -> tuple[SpecPackage, ...]:
    return tuple(
        sorted(
            packages,
            key = lambda p: (not p.recommended, not p.default, "multilingual" not in p.id.lower()),
        )
    )


def _packages(packages: Any) -> tuple[SpecPackage, ...]:
    if not isinstance(packages, (list, tuple)):
        return ()
    return tuple(p for p in packages if isinstance(p, SpecPackage))


def _names(values: Any) -> frozenset[str]:
    try:
        return frozenset(v for v in values if isinstance(v, str))
    except TypeError:
        return frozenset()


def _is_gguf(value: Any) -> bool:
    return isinstance(value, str) and value.lower() == "gguf"


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list:
    return value if isinstance(value, list) else []


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""
