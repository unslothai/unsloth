# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import importlib.util
import inspect
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import typer

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent

_MANIFEST_MODULE = None
_MANIFEST_LOADED = False


def _manifest_candidates(extra_roots: Sequence[Path] = ()) -> Iterable[Path]:
    yield _PACKAGE_ROOT / "studio" / "install_manifest.py"
    roots: List[Path] = [Path(sys.prefix), *extra_roots]
    for root in roots:
        for pattern in (
            "lib/python*/site-packages/studio/install_manifest.py",
            "Lib/site-packages/studio/install_manifest.py",
        ):
            yield from root.glob(pattern)


def load_install_manifest_module(extra_roots: Sequence[Path] = ()):
    """Load studio/install_manifest.py by file path, or None if unavailable.

    By path for the same reason as studio.backend.run: a partial
    site-packages/studio/ tree can shadow an editable install, which is exactly
    what this check exists to detect.
    """
    global _MANIFEST_MODULE, _MANIFEST_LOADED
    if _MANIFEST_LOADED:
        return _MANIFEST_MODULE

    _MANIFEST_LOADED = True
    for path in _manifest_candidates(extra_roots):
        if not path.is_file():
            continue
        spec = importlib.util.spec_from_file_location("studio.install_manifest", path)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except Exception:
            continue
        _MANIFEST_MODULE = module
        return _MANIFEST_MODULE
    return None


def _venv_root_for_module(module) -> Optional[Path]:
    path = _resolved(Path(getattr(module, "__file__", "") or ""))
    for parent in path.parents:
        if (parent / "pyvenv.cfg").is_file():
            for site_packages in _venv_site_packages(parent):
                try:
                    path.relative_to(_resolved(site_packages))
                except ValueError:
                    continue
                return parent
            return None
    return None


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _resolved(path: Path) -> Path:
    try:
        return path.resolve()
    except OSError:
        return path


def _venv_executables(root: Path) -> tuple[Path, ...]:
    return (
        (root / "Scripts" / "python.exe",)
        if os.name == "nt"
        else (root / "bin" / "python", root / "bin" / "python3")
    )


def _venv_site_packages(root: Path) -> List[Path]:
    def existing_inside_root(values) -> List[Path]:
        resolved_root = _resolved(root)
        out: List[Path] = []
        seen: set = set()
        for value in values:
            if not value:
                continue
            path = Path(value)
            if not path.is_dir():
                continue
            resolved = _resolved(path)
            if not resolved.is_relative_to(resolved_root) or resolved in seen:
                continue
            seen.add(resolved)
            out.append(path)
        return out

    if _resolved(root) == _resolved(Path(sys.prefix)):
        import sysconfig

        try:
            configured = sysconfig.get_paths()
        except Exception:
            configured = {}
        current = existing_inside_root(configured.get(key) for key in ("purelib", "platlib"))
        if current:
            return current

    probe = (
        "import json, sysconfig; "
        "p = sysconfig.get_paths(); "
        "print(json.dumps([p.get('purelib'), p.get('platlib')]))"
    )
    for executable in _venv_executables(root):
        if not executable.is_file():
            continue
        try:
            output = subprocess.check_output(
                [str(executable), "-I", "-c", probe],
                stderr = subprocess.DEVNULL,
                text = True,
                encoding = "utf-8",
                errors = "replace",
                timeout = 5,
            )
            values = json.loads(output)
        except (OSError, subprocess.SubprocessError, TypeError, ValueError, json.JSONDecodeError):
            continue
        active = existing_inside_root(values if isinstance(values, list) else [])
        if active:
            return active

    windows_site = root / "Lib" / "site-packages"
    if windows_site.is_dir():
        return [windows_site]

    try:
        config = (root / "pyvenv.cfg").read_text(encoding = "utf-8", errors = "replace")
    except OSError:
        config = ""
    match = re.search(r"(?im)^\s*version\s*=\s*(\d+\.\d+)", config)
    if match:
        versioned = root / "lib" / f"python{match.group(1)}" / "site-packages"
        if versioned.is_dir():
            return [versioned]

    candidates = sorted(root.glob("lib/python*/site-packages"))
    return candidates if len(candidates) == 1 else []


def _managed_root(extra_roots: Sequence[Path]) -> Optional[Path]:
    running = _resolved(Path(sys.prefix))
    for root in extra_roots:
        if (root / "pyvenv.cfg").is_file() and _resolved(root) != running:
            return root
    return None


# Mirror of studio/install_manifest.py; keep in sync.
_METADATA_TEXT_FILES = frozenset(("METADATA", "PKG-INFO", ""))
_SINGLE_READ_TYPE = None


def _header_block(text: str) -> str:
    cut = -1
    for separator in ("\n\n", "\r\n\r\n"):
        at = text.find(separator)
        if at != -1 and (cut == -1 or at + len(separator) < cut):
            cut = at + len(separator)
    return text if cut == -1 else text[:cut]


def _single_read(dist):
    global _SINGLE_READ_TYPE
    from importlib.metadata import PathDistribution

    if type(dist) is not PathDistribution:
        return dist
    if _SINGLE_READ_TYPE is None:

        class _SingleReadDistribution(PathDistribution):
            def read_text(self, filename):
                text = super().read_text(filename)
                if text and filename in _METADATA_TEXT_FILES:
                    return _header_block(text)
                return text

            @property
            def metadata(self):
                cached = self.__dict__.get("_unsloth_metadata")
                if cached is None:
                    cached = super().metadata
                    self.__dict__["_unsloth_metadata"] = cached
                return cached

        _SINGLE_READ_TYPE = _SingleReadDistribution
    return _SINGLE_READ_TYPE(dist._path)


def _distributions_in(root: Path) -> Optional[tuple[Dict[str, str], set[str]]]:
    paths = [str(path) for path in _venv_site_packages(root)]
    if not paths:
        return None
    from importlib.metadata import Distribution, DistributionFinder

    found: Dict[str, str] = {}
    conflicts: set[str] = set()
    for dist in Distribution.discover(context = DistributionFinder.Context(path = paths)):
        path = getattr(dist, "_path", None)
        stem = os.path.basename(os.fspath(path)) if path is not None else ""
        dist = _single_read(dist)
        try:
            name = dist.metadata.get("Name")
            if name:
                canonical = _canonical(name)
                version = dist.version or ""
                # A pip backup (~ prefix) left by a killed install is invalid to pip.
                if not version or canonical in found or stem.startswith("~"):
                    conflicts.add(canonical)
                if canonical not in found:
                    found[canonical] = version
                continue
        except Exception:
            pass
        path_name, separator, _version = stem.removesuffix(".dist-info").rpartition("-")
        if stem.endswith(".dist-info") and separator:
            conflicts.add(_canonical(path_name))
    return found, conflicts


def _requirements_root_in(root: Path) -> Optional[Path]:
    for path in _venv_site_packages(root):
        reqs = path / "studio" / "backend" / "requirements"
        if reqs.is_dir():
            return reqs
    probe = (
        "import json, pathlib, studio; "
        "print(json.dumps(str(pathlib.Path(studio.__file__).resolve().parent / "
        "'backend' / 'requirements')))"
    )
    for executable in _venv_executables(root):
        if not executable.is_file():
            continue
        try:
            reqs = Path(
                json.loads(
                    subprocess.check_output(
                        [str(executable), "-I", "-c", probe],
                        stderr = subprocess.DEVNULL,
                        text = True,
                        encoding = "utf-8",
                        errors = "replace",
                        timeout = 5,
                    )
                )
            )
        except (OSError, subprocess.SubprocessError, TypeError, ValueError, json.JSONDecodeError):
            continue
        if reqs.is_dir():
            return reqs
    return None


def _verify_install_supports(module, parameter: str) -> bool:
    try:
        return parameter in inspect.signature(module.verify_install).parameters
    except (TypeError, ValueError):
        return False


def install_state(extra_roots: Sequence[Path] = (), deep: bool = False) -> dict:
    """verify_install() result, or incomplete when the helper cannot be loaded.

    studio/install_manifest.py ships in the same wheel as this file, so a tree
    that has one without the other is a torn install, not an old one: a CLI
    predating both never reaches this code, and the desktop already calls it
    stale on desktop_manageability_version. Answering yes here would launch a
    backend whose own files may be just as absent.
    """
    module = load_install_manifest_module(extra_roots)
    if module is None:
        return {
            "ok": False,
            "manifest_ok": False,
            "deps_ok": False,
            "missing": [],
            "reason": "studio_install_manifest_missing",
        }
    root = _managed_root(extra_roots) or _venv_root_for_module(module)
    foreign = root is not None and _resolved(root) != _resolved(Path(sys.prefix))
    foreign_distributions = _distributions_in(root) if foreign else None
    installed = foreign_distributions[0] if foreign_distributions is not None else None
    installed_conflicts = foreign_distributions[1] if foreign_distributions is not None else set()
    req_root = _requirements_root_in(root) if foreign else None
    if foreign and (foreign_distributions is None or req_root is None):
        return {
            "ok": False,
            "manifest_ok": False,
            "deps_ok": False,
            "missing": [],
            "reason": "studio_install_incomplete",
        }
    try:
        if (
            installed is not None
            and req_root is not None
            and _verify_install_supports(module, "installed")
        ):
            kwargs = {"root": root, "req_root": req_root, "installed": installed}
            if _verify_install_supports(module, "installed_conflicts"):
                kwargs["installed_conflicts"] = installed_conflicts
            if deep and _verify_install_supports(module, "deep"):
                kwargs["deep"] = True
                if _verify_install_supports(module, "scan_paths"):
                    paths = [str(path) for path in _venv_site_packages(root)]
                    if paths:
                        kwargs["scan_paths"] = paths
            return module.verify_install(**kwargs)
        # Off for `desktop-capabilities`: its 10s preflight timeout would repair a healthy venv.
        deep_kwargs = {"deep": True} if (deep and _verify_install_supports(module, "deep")) else {}
        state = module.verify_install(root = root, **deep_kwargs)
        if foreign and not state["deps_ok"]:
            # The manifest is from another venv but the dependency walk ran in this one, so ignore the walk's result.
            state = dict(state, deps_ok = True, missing = [])
            state["ok"] = state["manifest_ok"]
            state["reason"] = None if state["ok"] else state["reason"]
        return state
    except Exception as exc:
        return {
            "ok": False,
            "manifest_ok": False,
            "deps_ok": False,
            "missing": [],
            "reason": f"studio_install_check_failed:{type(exc).__name__}",
        }


def _scan_paths() -> Dict[str, list]:
    import sysconfig

    paths = []
    seen: set = set()
    for key in ("purelib", "platlib"):
        try:
            entry = sysconfig.get_paths().get(key)
        except Exception:
            continue
        if not entry or not os.path.isdir(entry):
            continue
        try:
            resolved = os.path.realpath(entry)
        except OSError:
            resolved = entry
        if resolved in seen:
            continue
        seen.add(resolved)
        paths.append(entry)
    return {"path": paths} if paths else {}


_SHARED_NON_RUNTIME_ROOTS = frozenset(
    (
        "test",
        "tests",
        "doc",
        "docs",
        "example",
        "examples",
        "benchmark",
        "benchmarks",
        "sample",
        "samples",
        "scripts",
    )
)

_INSTALLER_REWRITTEN_NAMES = frozenset(("package-lock.json",))

_MANAGED_LAUNCHER_NAME = "unsloth.exe"


def _shared_non_runtime(rel: str) -> bool:
    parts = tuple(p for p in rel.replace("\\", "/").split("/") if p and p != ".")
    return len(parts) > 1 and parts[0] in _SHARED_NON_RUNTIME_ROOTS


def _installer_rewritten(rel: str) -> bool:
    parts = [p for p in rel.replace("\\", "/").split("/") if p and p != "."]
    if not parts:
        return False
    if parts[-1] in _INSTALLER_REWRITTEN_NAMES:
        return True
    return (
        len(parts) >= 2
        and ".." in parts
        and parts[-2].lower() == "scripts"
        and parts[-1].lower() == _MANAGED_LAUNCHER_NAME
    )


def _installed_distribution_groups():
    from importlib.metadata import distributions

    groups: Dict[str, list] = {}
    for dist in distributions(**_scan_paths()):
        dist = _single_read(dist)
        try:
            name = dist.metadata.get("Name")
        except Exception:
            name = None
        if name:
            try:
                version = dist.version
            except Exception:
                version = None
            groups.setdefault(_canonical(name), []).append((dist, name, bool(version)))
            continue
        path = getattr(dist, "_path", None)
        stem = os.path.basename(os.fspath(path)) if path is not None else ""
        path_name, separator, _version = stem.removesuffix(".dist-info").rpartition("-")
        if stem.endswith(".dist-info") and separator and path_name:
            groups.setdefault(_canonical(path_name), []).append((dist, path_name, False))
    return groups


def installed_metadata_conflicts(
    limit: int = 8,
    *,
    names: Optional[Sequence[str]] = None,
    exclude_names: Sequence[str] = (),
) -> List[str]:
    """Distributions with multiple metadata records for one canonical name.

    A duplicate is an ambiguous install, even when both records name the same
    version: importlib.metadata.version() takes the first finder result rather
    than identifying which RECORD owns the package tree, so none can drive the
    file-damage check until the package is reinstalled. A single unreadable
    record counts too, matching install_manifest.metadata_conflict(): pip
    cannot parse it either, so it must be reported rather than skipped.
    """
    included = None if names is None else {_canonical(name) for name in names}
    excluded = {_canonical(name) for name in exclude_names}
    found: List[str] = []
    groups = _installed_distribution_groups()
    for canonical in sorted(groups):
        if (included is not None and canonical not in included) or canonical in excluded:
            continue
        records = groups[canonical]
        if len(records) < 2 and all(readable for _dist, _name, readable in records):
            continue
        details: List[str] = []
        for dist, _name, _readable in records:
            try:
                version = dist.version or "unknown version"
            except Exception:
                version = "unknown version"
            metadata_path = getattr(dist, "_path", None)
            location = Path(str(metadata_path)).name if metadata_path else "unknown metadata path"
            details.append(f"{version} at {location}")
        detail = ", ".join(sorted(details))
        problem = "multiple metadata records" if len(records) > 1 else "unreadable metadata"
        found.append(f"{canonical}: {problem} ({detail})")
        if len(found) >= limit:
            break
    return found


def _in_linked_folder(target, rel: str) -> bool:
    folder = Path(target).parent
    folders = [folder, *folder.parents][: rel.count("/")]
    return folder.is_dir() and any(path.is_symlink() for path in folders)


def damaged_installed_files(limit: int = 8) -> List[str]:
    """Installed files that are gone, or shorter than pip recorded.

    pip treats intact metadata as already satisfied, so an update reinstalls
    nothing when a package's FILES are damaged: it reports success and the
    backend dies on import at boot. A missing-package check cannot see this,
    since the damaged module still imports; the observed failure was `cannot
    import name 'Depends' from 'fastapi'`. Comparing RECORD against the
    filesystem does see it, and imports nothing, so it costs under a second.

    Only shrinkage and disappearance count, and only for paths a single
    distribution claims. When two claim one path (descript-audio-codec ships a
    top-level tests/__init__.py that another package overwrites) whichever copy
    landed is the one on disk, so its size says nothing about either RECORD, in
    EITHER direction. Sizes are therefore compared after the scan, once
    multiply-owned paths are known.

    Rows that cannot be import-time damage are dropped up front, and a file our
    own setup rewrites keeps its existence check but loses its size: the answer
    to a finding is "reinstall over the top", so a file no reinstall would
    change must not produce one. See _shared_non_runtime, _installer_rewritten.

    Multiple records for one canonical name are excluded entirely, none being
    authoritative: an older RECORD can legitimately name files a newer wheel
    removed, while picking the first or highest also fails after an interrupted
    upgrade or a downgrade. Callers surface that through
    installed_metadata_conflicts().

    Scanned over this interpreter's own site-packages, not all of sys.path: a
    damaged distribution reachable only through an inherited PYTHONPATH would
    otherwise fail every update from outside the installation, where neither
    printed repair command reaches. RECORD is parsed directly rather than read
    through Distribution.files, which drops entries whose file is gone and so
    can never report a deletion.

    Describes this interpreter's environment. Callers that may be running
    outside the managed venv should check first; see install_state().
    """
    import csv
    import io

    entries: List[tuple] = []
    owners: Dict[str, int] = {}
    for records in _installed_distribution_groups().values():
        ambiguous = len(records) > 1 or not all(readable for _dist, _name, readable in records)
        for dist, name, _readable in records:
            try:
                record = dist.read_text("RECORD")
            except Exception:
                continue
            if not record:
                continue
            for row in csv.reader(io.StringIO(record)):
                rel = row[0] if row else ""
                if not rel or rel.endswith("/"):
                    continue
                if ".dist-info/" in rel or ".egg-info/" in rel or rel.endswith((".pyc", ".a")):
                    continue
                try:
                    target = dist.locate_file(rel)
                except Exception:
                    continue
                key = os.path.normcase(str(target))
                # An unverifiable row still owns its path.
                owners[key] = owners.get(key, 0) + 1
                if ambiguous or _shared_non_runtime(rel):
                    continue
                recorded: Optional[int] = None
                if len(row) >= 3 and row[2] and not _installer_rewritten(rel):
                    try:
                        recorded = int(row[2])
                    except ValueError:
                        recorded = None
                entries.append((name, rel, recorded, target, key))

    found: List[str] = []
    for name, rel, recorded, target, key in entries:
        try:
            info = target.stat()
        except OSError:
            if _in_linked_folder(target, rel):
                continue
            found.append(f"{name}: {rel} is missing")
        else:
            if not stat.S_ISREG(info.st_mode):
                found.append(f"{name}: {rel} is not a regular file")
            elif owners[key] == 1 and recorded is not None and info.st_size < recorded:
                found.append(f"{name}: {rel} is {info.st_size} bytes, expected {recorded}")
        if len(found) >= limit:
            return found
    return found


def running_outside_managed_venv(extra_roots: Sequence[Path] = ()) -> bool:
    """True outside the managed venv; a pip-installed CLI can drive updates into another venv."""
    if not (Path(sys.prefix) / "pyvenv.cfg").is_file():
        return True
    return _managed_root(extra_roots) is not None


def _missing_studio_packages() -> List[str]:
    module = load_install_manifest_module()
    if module is None:
        return []
    try:
        return list(module.missing_requirements())
    except Exception:
        return []


_IMPORT_TO_DISTRIBUTION = {
    "jwt": "pyjwt",
    "docx": "python-docx",
    "fitz": "pymupdf",
}


@contextlib.contextmanager
def studio_backend_imports(feature: str = "This command", *, studio_only: bool = False):
    """Report a missing dependency as a message instead of a traceback.

    Only ModuleNotFoundError is intercepted; any other ImportError from the
    backend is a real bug and keeps its traceback.

    Every CLI backend import goes through here, so the cache env is pinned here too: `export` and
    `list-checkpoints` reach studio.backend.core.export without calling
    ensure_studio_backend_path(), and would import unsloth_zoo.compiler with
    UNSLOTH_COMPILE_LOCATION unset, writing unsloth_compiled_cache into the working dir (#8865).
    """
    from unsloth_cli._inference import ensure_studio_backend_path

    ensure_studio_backend_path()
    try:
        yield
    except ModuleNotFoundError as exc:
        studio_missing = _missing_studio_packages()
        trigger = exc.name or ""
        # Match on the distribution name, not the import name: `pip install jwt` installs the wrong package.
        top = trigger.split(".", 1)[0]
        needed = _IMPORT_TO_DISTRIBUTION.get(top, top)
        wanted = _canonical(needed)
        from_studio = not trigger or any(_canonical(name) == wanted for name in studio_missing)
        if studio_only and not from_studio:
            raise
        typer.echo(
            f"Error: {feature} needs {needed or 'a dependency'}, which is not installed.",
            err = True,
        )
        others = [name for name in studio_missing if _canonical(name) != wanted]
        if others:
            typer.echo(f"  also missing: {', '.join(others)}", err = True)
        typer.echo("", err = True)
        if not from_studio:
            typer.echo(f"  Install it:      pip install {needed}", err = True)
        if from_studio or others:
            typer.echo("  Unsloth install:  unsloth studio update", err = True)
            typer.echo('  Plain pip:       pip install "unsloth[studio]"', err = True)
        raise typer.Exit(code = 1) from None
