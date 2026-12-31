# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import re
import subprocess
import sys
import threading
from pathlib import Path

from .engine_specs import Command, INSTALLED_MARKER, Launch, ServerEngine, register

_LISTENER_FILE = "listener.json"
# "Downloading the model files: 12.3 of 66.4 GB"; SHA-256 checks print figures after "Checking".
_DOWNLOADED_GB = re.compile(r"^\s*Downloading\b.*?\b(\d+(?:\.\d+)?) of (\d+(?:\.\d+)?) GB\b")

_RELEASES = "https://github.com/Niko1221/Strata/releases/download"
# Release assets are mutable: pin the installers of `Strata.version`; each checks the rest itself.
_INSTALLER_SHA256 = {
    "install.sh": "78dcd25f3263436f9af8b0cd19734859097610f586d0557b7b489f56e74a61dc",
    "install.ps1": "231b6323ecd99b42ac645056a9c5d162b2e1610ad6d4a8956b24de996c86dde9",
}
_FETCH = """
import sys, urllib.request
with urllib.request.urlopen(sys.argv[1], timeout = 120) as response:
    open(sys.argv[2], "wb").write(response.read())
print("Downloaded the Strata installer")
"""


def _homes(env_path: Path) -> dict:
    homes = {
        "STRATA_DATA_DIR": str(env_path / "share" / "strata"),
        "STRATA_BIN_DIR": str(env_path / "bin"),
        "XDG_DATA_HOME": str(env_path / "share"),
        "XDG_CONFIG_HOME": str(env_path / "config"),
        "XDG_STATE_HOME": str(env_path / "state"),
        "XDG_CACHE_HOME": str(env_path / "cache"),
    }
    if platform.system() == "Windows":
        # Windows Strata keeps settings.json and profiles under %APPDATA%, shared with a standalone Strata.
        homes["APPDATA"] = homes["XDG_CONFIG_HOME"]
    return homes


def _cli(env_path: Path) -> list[Path]:
    if platform.system() != "Windows":
        return [env_path / "bin" / "strata"]
    current = env_path / "share/strata/terminal/current"
    pointer = current / "current.txt"
    if pointer.is_file():
        current = Path(pointer.read_text(encoding = "utf-8", errors = "replace").strip())
    return [current / "python" / "python.exe", current / "strata.py"]


_QWEN4_BUILDS = {
    "UD-Q4_K_XL": 24_719_106_144,
    "UD-IQ4_XS": 20_516_282_464,
    "UD-IQ3_XXS": 17_214_963_808,
}
_TABLE = "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
_TABLE_BYTES = 11_520_258_240
_READER = "mmproj-BF16.gguf"
_FAMILY = "qwen4-35b-a3b"
STRATA_CACHE_DIR = ".unsloth-strata"
QWEN4_REPO = "unsloth/Qwen4-35B-A3B-GGUF"


def qwen4_catalog_build(model, gguf_file):
    """Only the official Hub selection may be resolved through Strata's signed catalog."""
    if not isinstance(model, str) or model.lower() != QWEN4_REPO.lower():
        return None
    for build in _QWEN4_BUILDS:
        if gguf_file == f"{build}/Qwen4-35B-A3B-{build}-00001-of-00002.gguf":
            return build
    return None


def is_qwen4_catalog_selection(model, variant) -> bool:
    return (
        isinstance(model, str)
        and model.lower() == QWEN4_REPO.lower()
        and isinstance(variant, str)
        and variant.upper() in _QWEN4_BUILDS
    )


def _saved_data_dir(env_path: Path) -> Path | None:
    # Strata saves the last --data-dir (APPDATA points at config on Windows too).
    settings = env_path / "config" / "strata" / "settings.json"
    try:
        saved = json.loads(settings.read_text(encoding = "utf-8")).get("data_dir")
        if isinstance(saved, str) and Path(saved).is_absolute():
            return Path(saved)
    except (AttributeError, OSError, ValueError):
        pass
    return None


def _original_data_dir(env_path: Path, windows: bool) -> Path:
    return env_path / "models" if windows else env_path / "share" / "strata"


def _has_model_data(data: Path) -> bool:
    # Strata's setup.DATA_ITEMS. These may contain prepared files or partial downloads.
    for name in ("models", "packs", "mtp"):
        try:
            if next((data / name).iterdir(), None) is not None:
                return True
        except FileNotFoundError:
            continue
    return False


def has_install_model_data(env_path: Path) -> bool:
    try:
        original = _original_data_dir(env_path, platform.system() == "Windows")
        # Without --data-dir Strata keeps its library in Strata-data and saves that path.
        dirs = [original, original / "Strata-data"]
        saved = _saved_data_dir(env_path)
        if saved is not None and saved.is_relative_to(env_path):
            dirs.append(saved)
        return any(_has_model_data(d) for d in dirs)
    except OSError:
        # A transient read error must not authorize pruning a model library.
        return True


def _auto_drafts(gpu_ids: list) -> bool:
    # Strata's auto leaves the draft layer off below 6 GiB (qwen4_fit.mtp_auto_on and setup.effective_vram_gb).
    from utils.hardware import nvidia
    from .engine_install import gpu_platform

    if gpu_platform() != "cuda":
        return True
    for row in nvidia.get_visible_gpu_utilization(list(gpu_ids))["devices"]:
        free = row.get("vram_free_bytes")
        usable = row.get("vram_total_gb") if free is None else free / 1024**3
        if usable is not None and usable < 6:
            return False
    return True


def _prepared_model_dir(
    data: Path,
    env_path: Path,
    build: str,
    *,
    complete = False,
) -> Path | None:
    # A prepared profile can outlive its download.
    profile = env_path / "share/strata/install" / f"strata-{_FAMILY}-{build.lower()}.json"
    try:
        if complete and platform.system() == "Windows" and not profile.is_file():
            profile = env_path / "install" / profile.name
        config = json.loads(profile.read_text(encoding = "utf-8"))
        args = config["args"]
        native = Path(args[args.index("--native") + 1])
        if not (native.is_absolute() and native.is_relative_to(data) and native.is_file()):
            return None
        if not complete:
            return native.parent
        table = Path(args[args.index("--ple-gguf") + 1])
        pack = Path(args[args.index("--pack") + 1])
        experts = Path(args[args.index("--expert-profile") + 1])
        tokenizer = Path(config["tokenizer"])
        draft = config.get("qwen4_mtp")
        vision = (config.get("vision") or {}).get("mmproj")
        if (
            native.stat().st_size > 0
            and table.is_relative_to(data)
            and native.is_relative_to(table.parent)
            and _finished_shard(table, _TABLE_BYTES)
            and pack.parent == data / "packs"
            and (pack / "native_experts.txt").is_file()
            and (tokenizer / "vocab.json").is_file()
            and experts.is_file()
            and (not draft or (Path(draft) / "dense.bin").is_file())
            and (not vision or Path(vision).is_file())
        ):
            return table.parent
    except (AttributeError, IndexError, KeyError, OSError, TypeError, ValueError):
        pass
    return None


def _has_legacy_model(
    data: Path,
    build: str | None,
    env_path: Path,
    shared = False,
    partial = True,
) -> bool:
    models = data / "models"
    try:
        if build:
            # shared: another build's files count too, the table and reader serve every build.
            builds = list(_QWEN4_BUILDS) if shared else [build]
            names = [f"Qwen4-35B-A3B-{b}-00001-of-00002.gguf" for b in builds]
            names += [_TABLE, _READER] if shared else []
            folder = models / _FAMILY
            suffixes = ("", ".part") if partial else ("",)
            if any((folder / (n + s)).is_file() for n in names for s in suffixes):
                return True
            return any(_prepared_model_dir(data, env_path, b) for b in builds)
        return _has_model_data(data)
    except OSError:
        return False


def _data_roots(
    env_path: Path, library: Path | None, windows: bool, *, catalog: bool
) -> tuple[Path, list[tuple[Path, Path]]]:
    saved = _saved_data_dir(env_path)
    original = _original_data_dir(env_path, windows)
    # Older Linux launches passed no --data-dir, so Strata used its saved setting.
    legacy = original if windows else saved or original
    current = (legacy, saved, original, library) if catalog else (legacy, library)
    roots = [(d, env_path) for d in current if d]
    if env_path.name.startswith("env-"):
        for prior in sorted(env_path.parent.glob("env-*")):
            if prior == env_path or prior.is_symlink() or not (prior / INSTALLED_MARKER).is_file():
                continue
            for d in (_saved_data_dir(prior), _original_data_dir(prior, windows)):
                if d:
                    roots.append((d, prior))
    return legacy, list(dict.fromkeys(roots))


def _preferred_data_dir(roots: list[tuple[Path, Path]], build: str | None) -> Path | None:
    return next(
        (
            data
            for shared, partial in ((False, False), (False, True), (True, True))
            for data, owner in roots
            if _has_legacy_model(data, build, owner, shared, partial)
        ),
        None,
    )


def _finished_shard(path: Path, size: int) -> bool:
    try:
        return (
            path.is_file()
            and path.stat().st_size == size
            and not path.with_name(path.name + ".part").exists()
        )
    except OSError:
        return False


def _local_catalog_copy(
    roots: list[tuple[Path, Path]], env_path: Path, build: str
) -> tuple[Path, Path] | None:
    for data in dict.fromkeys(d for d, _ in roots):
        folder = data / "models" / _FAMILY
        first = folder / f"Qwen4-35B-A3B-{build}-00001-of-00002.gguf"
        if _finished_shard(first, _QWEN4_BUILDS[build]) and _finished_shard(
            folder / _TABLE, _TABLE_BYTES
        ):
            return data, folder
        prepared = _prepared_model_dir(data, env_path, build, complete = True)
        if prepared is not None:
            return data, prepared
    return None


def cached_catalog_models() -> list[dict[str, str]]:
    from utils.hf_cache_settings import get_hf_cache_paths
    from .engine_install import installed

    info = installed("strata")
    if info is None:
        return []
    env_path = Path(info["path"])
    library = get_hf_cache_paths().hub_cache / STRATA_CACHE_DIR
    _, roots = _data_roots(env_path, library, platform.system() == "Windows", catalog = True)
    return [
        {"repo_id": QWEN4_REPO, "quant": build}
        for build in _QWEN4_BUILDS
        if _local_catalog_copy(roots, env_path, build)
    ]


def _complete_copy(snapshot: Path, gguf_file: str, build: str) -> bool:
    from hub.utils.gguf_sources import cached_gguf_source_partial

    first = snapshot / gguf_file
    second = first.with_name(first.name.replace("-00001-of-", "-00002-of-"))
    try:
        return (
            first.is_file()
            and second.is_file()
            and not cached_gguf_source_partial(QWEN4_REPO, build, snapshot)
        )
    except OSError:
        return False


def _other_cached_copy(launch: Launch, gguf_file: str, build: str) -> Path | None:
    from core.inference.model_cache_search import find_in_hub_caches
    from hub.utils.gguf import iter_hf_cache_snapshots

    tried = {os.path.normcase(os.path.realpath(launch.hub_cache))}

    def complete_copies(hub_cache: Path) -> list[Path] | None:
        key = os.path.normcase(os.path.realpath(hub_cache))
        if key in tried:
            return None
        tried.add(key)
        snapshots = iter_hf_cache_snapshots(QWEN4_REPO, root = hub_cache)
        return [s for s in snapshots if _complete_copy(s, gguf_file, build)] or None

    # The Hub check stays outside the search, whose time-bounded probe would drop a copy while the Hub is slow.
    while True:
        try:
            copies = find_in_hub_caches(QWEN4_REPO, complete_copies)
        except Exception as exc:  # noqa: BLE001 - the active cache still counts
            logging.getLogger(__name__).debug("Strata cache search failed: %s", exc)
            return None
        if not copies:
            return None
        accepted = next((s for s in copies if _whole_on_the_hub(s, gguf_file)), None)
        if accepted is not None:
            return accepted


def is_cached_catalog_copy(snapshot: Path, variant: str) -> bool:
    """Without a complete copy in a cache the launch searches, Strata would download the build."""
    from core.inference.model_cache_search import find_in_hub_caches
    from hub.utils.hf_cache_state import same_existing_path

    build = variant.upper()
    if not _complete_copy(snapshot, f"{build}/Qwen4-35B-A3B-{build}-00001-of-00002.gguf", build):
        return False
    hub_cache = snapshot.parents[2]
    return bool(
        find_in_hub_caches(QWEN4_REPO, lambda root: same_existing_path(root, hub_cache) or None)
    )


def _place(source: Path, dest: Path) -> None:
    if dest.exists() and os.path.samefile(dest, source):
        return
    temporary = dest.with_name(dest.name + ".unsloth-link")
    temporary.unlink(missing_ok = True)
    try:
        temporary.symlink_to(source)
    except OSError:
        # Windows symlinks need a privilege; hard links do not, but need the same volume.
        os.link(source, temporary)
    try:
        os.replace(temporary, dest)
    except OSError:
        temporary.unlink(missing_ok = True)
        raise


_SOURCES = ".unsloth-sources.json"
# Serialises link-folder edits between a load and the background pruner.
_LINKS_LOCK = threading.Lock()


def _recorded_sources(folder: Path) -> dict:
    try:
        sources = json.loads((folder / _SOURCES).read_text(encoding = "utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(sources, dict):
        return {}
    # Plain file names only, so a damaged record can never name a path outside the folder.
    return {
        name: source
        for name, source in sources.items()
        if isinstance(name, str) and isinstance(source, str) and name == Path(name).name
    }


def _write_sources(folder: Path, sources: dict) -> None:
    # Renamed into place, so a link planted at the record is replaced, never written through.
    record = folder / _SOURCES
    if not sources:
        record.unlink(missing_ok = True)
        return
    temporary = folder / f"{_SOURCES}.tmp"
    temporary.unlink(missing_ok = True)
    temporary.write_text(json.dumps(sources), encoding = "utf-8")
    os.replace(temporary, record)


def _remove_placed(folder: Path, names) -> set:
    from .audio_cpp_files import _unlink_link

    removed = set()
    for name in names:
        if name in ("", ".", "..", _SOURCES):
            continue
        _unlink_link(folder / name)
        if not os.path.lexists(folder / name):
            removed.add(name)
    return removed


def prune_cached_build_links(hub_cache: Path, keep: str | None = None) -> None:
    """Prunes links to deleted cache files (a hard link keeps the model on disk); never follows a link."""
    from .audio_cpp_files import _is_link

    root = hub_cache / STRATA_CACHE_DIR / "files"
    try:
        if _is_link(root) or not root.is_dir():
            return
        for folder in root.iterdir():
            if folder.name == keep or _is_link(folder) or not folder.is_dir():
                continue
            sources = _recorded_sources(folder)
            # Probed unlocked (a stalled mount blocks here); a load may relink the folder meanwhile.
            if not sources or all(_source_exists(source) for source in sources.values()):
                continue
            with _LINKS_LOCK:
                current = _recorded_sources(folder)
                stale = {n for n, s in sources.items() if current.get(n) == s}
                removed = _remove_placed(folder, stale)
                _write_sources(folder, {n: s for n, s in current.items() if n not in removed})
                if next(folder.iterdir(), None) is None:
                    folder.rmdir()
    except OSError as exc:
        logging.getLogger(__name__).debug("Strata link pruning failed: %s", exc)


def _source_exists(source: str) -> bool:
    return Path(source).is_file()


def _whole_on_the_hub(snapshot: Path, gguf_file: str) -> bool:
    from .llama_cpp import _cached_candidate_matches_revision_size

    second = gguf_file.replace("-00001-of-", "-00002-of-")
    candidate = (str(snapshot / gguf_file), gguf_file, [second], snapshot)
    return _cached_candidate_matches_revision_size(QWEN4_REPO, candidate, None)


def _cached_build(launch: Launch, gguf_file: str, build: str) -> Path | None:
    """Strata accepts a complete GGUF whose SHA-256 differs from its catalog's, so none is checked here."""
    from hub.utils.gguf import iter_hf_cache_snapshots
    from .audio_cpp_files import _is_link, _unlink_link

    snapshots = (
        s
        for s in iter_hf_cache_snapshots(QWEN4_REPO, root = launch.hub_cache)
        if _complete_copy(s, gguf_file, build)
    )
    snapshot = next((s for s in snapshots if _whole_on_the_hub(s, gguf_file)), None)
    snapshot = snapshot or _other_cached_copy(launch, gguf_file, build)
    if snapshot is None:
        return None
    first = snapshot / gguf_file
    second = first.with_name(first.name.replace("-00001-of-", "-00002-of-"))
    # The reader must sit beside the shards and is unchanged across revisions, so older copies serve.
    siblings = sorted(p for p in snapshot.parent.iterdir() if p != snapshot)
    reader = next(
        (
            s / name
            for s in (snapshot, *siblings)
            for name in (_READER, "mmproj-F16.gguf", "mmproj-F32.gguf")
            if (s / name).is_file()
        ),
        None,
    )
    files = [path for path in (first, second, reader) if path is not None]
    folder = launch.hub_cache / STRATA_CACHE_DIR / "files" / build
    try:
        wanted = {path.name: str(path.resolve(strict = True)) for path in files}
        with _LINKS_LOCK:
            for path in (folder.parent, folder):
                if _is_link(path):
                    _unlink_link(path)
                    if _is_link(path):
                        raise OSError(f"cannot remove the link at {path.name}")
            folder.mkdir(parents = True, exist_ok = True)
            recorded = _recorded_sources(folder)
            removed = _remove_placed(folder, set(recorded) - set(wanted))
            placed = {name: source for name, source in recorded.items() if name not in removed}
            new = set()
            try:
                for name, source in wanted.items():
                    _place(Path(source), folder / name)
                    if name not in placed:
                        new.add(name)
                    placed[name] = source
            finally:
                try:
                    _write_sources(folder, placed)
                except OSError:
                    # Unrecorded links would never be pruned, so remove this call's own.
                    _remove_placed(folder, new)
                    raise
            return folder
    except OSError as exc:
        logging.getLogger(__name__).warning(
            "Unable to link the cached Strata files (%s).",
            type(exc).__name__,
        )
        return None


def _count_message(message: dict) -> dict:
    role = message.get("role")
    content = message.get("content") or ""
    if role == "tool":
        block = {
            "type": "tool_result",
            "tool_use_id": message.get("tool_call_id"),
            "content": content,
        }
        return {"role": "user", "content": [block]}
    if role == "assistant" and (message.get("tool_calls") or message.get("reasoning_content")):
        blocks = []
        if message.get("reasoning_content"):
            blocks.append({"type": "thinking", "thinking": message["reasoning_content"]})
        if isinstance(content, list):
            blocks.extend(content)
        elif content:
            blocks.append({"type": "text", "text": content})
        for call in message.get("tool_calls") or ():
            fn = call.get("function", call)
            # The pinned endpoint parses serialized arguments like chat, even for truncated replayed calls.
            blocks.append(
                {
                    "type": "tool_use",
                    "id": call.get("id"),
                    "name": fn["name"],
                    "input": fn.get("arguments"),
                }
            )
        return {"role": role, "content": blocks}
    return message


FULL_INSTALL_REQUIRED = (
    "Strata needs PyTorch, which this install does not have. To use it, upgrade to the full install: in the "
    "desktop app, open Settings > General > Install type > Upgrade to full install."
)


class Strata(ServerEngine):
    id = "strata"
    name = "Strata"
    version = "0.2.48"
    systems = ("Linux", "Windows")
    formats = ("gguf",)
    gpu_platforms = ("cuda", "rocm")
    exact_token_count = True
    # --gpu takes nvidia-smi rows (KFD order on AMD), and Strata masks its engine to them.
    sets_device_mask = True
    # The HIP targets in the feed of `version`, across its models: recheck them when it changes.
    rocm_gfx = (
        "gfx1030",
        "gfx1031",
        "gfx1032",
        "gfx1100",
        "gfx1101",
        "gfx1102",
        "gfx1103",
        "gfx1150",
        "gfx1151",
        "gfx1200",
        "gfx1201",
    )
    picks_context = True
    stop_timeout = 60.0
    fingerprint = ("/health", lambda body: body.get("service") == "strata")
    prompt_progress = True

    def install_reason(self) -> str | None:
        from importlib.util import find_spec

        from utils.hardware.hardware import _installed_without_torch

        if _installed_without_torch() or find_spec("torch") is None:
            return FULL_INSTALL_REQUIRED
        return None

    def install(self, env_path, run, progress):
        feed = f"{_RELEASES}/v{self.version}"
        windows = platform.system() == "Windows"
        installer = env_path / ("install.ps1" if windows else "install.sh")
        progress("downloading", "Downloading Strata")
        run([sys.executable, "-I", "-c", _FETCH, f"{feed}/{installer.name}", installer])
        digest = hashlib.sha256(installer.read_bytes()).hexdigest()
        if digest != _INSTALLER_SHA256[installer.name]:
            installer.unlink(missing_ok = True)
            raise RuntimeError(
                f"The Strata {self.version} installer does not match its pinned checksum."
            )
        progress("installing", "Installing Strata")
        argv = (
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
            ]
            if windows
            else ["sh"]
        )
        env = {**_homes(env_path), "STRATA_FEED": feed, "STRATA_NO_PATH": "1"}
        if windows:
            # The feed check otherwise writes under %LOCALAPPDATA%\Strata.
            env["STRATA_COMPONENTS_DIR"] = str(env_path / "components")
            env["STRATA_RUNTIME_DIR"] = str(env_path / "runtime")
        run([*argv, installer], env = env)

    def check_model(self, model_dir, config) -> None:
        if model_dir is None:
            return
        from utils.native_path_leases import redact_native_paths
        from utils.subprocess_compat import windows_hidden_subprocess_kwargs
        from .engine_install import engine_lease, installed, install_environment

        with engine_lease(self.id):
            info = installed(self.id)
            if info is None:
                raise ValueError("Install Strata before loading a local model.")
            env_path = Path(info["path"])
            selected = Path(getattr(config, "gguf_file", None) or model_dir).expanduser().absolute()
            env = {**install_environment(), **_homes(env_path), "PYTHONIOENCODING": "utf-8"}
            if platform.system() == "Windows":
                env.update(
                    STRATA_COMPONENTS_DIR = str(env_path / "components"),
                    LOCALAPPDATA = str(env_path / "state"),
                )
            try:
                check = subprocess.run(
                    [*_cli(env_path), "models", "import", "--plan", "--", selected],
                    env = env,
                    stdin = subprocess.DEVNULL,
                    stdout = subprocess.DEVNULL,
                    stderr = subprocess.PIPE,
                    encoding = "utf-8",
                    errors = "replace",
                    timeout = 60,
                    **windows_hidden_subprocess_kwargs(),
                )
            except subprocess.TimeoutExpired as exc:
                raise ValueError("Strata timed out inspecting the selected model files.") from exc
            if check.returncode:
                detail = redact_native_paths(check.stderr.strip())[-1200:]
                raise ValueError(detail or "Strata could not validate the selected model files.")

    def command(self, launch: Launch) -> Command:
        windows = platform.system() == "Windows"
        env = _homes(launch.env_path)
        cli = _cli(launch.env_path)
        if windows:
            env["STRATA_COMPONENTS_DIR"] = str(launch.env_path / "components")
            # Scope launch --stop to this load, including when another terminal is serving.
            env["LOCALAPPDATA"] = str(launch.workdir)
            from .strata_native_server import LISTENER_ENV

            env[LISTENER_ENV] = str(launch.workdir / _LISTENER_FILE)
        gguf_file = launch.options.get("gguf_file")
        build = qwen4_catalog_build(launch.served_name, gguf_file)
        catalog = build and not launch.model_path
        linked = launch.hub_cache / STRATA_CACHE_DIR if catalog and launch.hub_cache else None
        legacy, roots = _data_roots(
            launch.env_path,
            linked if catalog else launch.model_data_dir,
            windows,
            catalog = bool(catalog),
        )
        local_only = catalog and launch.options.get("strata_local_only")
        keep = None if local_only else _preferred_data_dir(roots, build if catalog else None)
        data = keep or launch.model_data_dir or legacy
        mtp = launch.options.get("mtp")
        if catalog:
            model_args = ["--family", _FAMILY, "--model", build]
            local = _local_catalog_copy(roots, launch.env_path, build) if local_only else None
            shard = Path("models") / _FAMILY / Path(gguf_file).name
            has_build = not local_only and any(
                (d / shard).is_file() or (d / f"{shard}.part").is_file() for d, _ in roots
            )
            cached = (
                None
                if local or linked is None or has_build
                else _cached_build(launch, gguf_file, build)
            )
            if local is not None:
                data, folder = local
                model_args += ["--model-path", folder]
            elif local_only and cached is None:
                raise ValueError("The cached Strata model files are no longer available.")
            if linked is not None:
                # Off the load path: a source on a stalled network mount blocks its probe.
                threading.Thread(
                    target = prune_cached_build_links,
                    args = (launch.hub_cache, build if cached else None),
                    daemon = True,
                ).start()
            if cached is not None:
                model_args += ["--model-path", cached / Path(gguf_file).name]
                data = keep or linked
                # Strata's auto skips a prepared draft layer; Studio resolves auto only while it is missing.
                layer = data / "models" / _FAMILY / "prepared" / build / "mtp-rt" / "dense.bin"
                if not local_only and mtp == "auto" and not layer.is_file():
                    mtp = "on" if _auto_drafts(launch.gpu_ids) else mtp
        else:
            model_args = ["--model-path", launch.model_path]
        # `--mtp` only knows auto|on|off. DFlash2 is named by `--drafting` instead, and
        # Strata drops the MTP flags of its own accord once DFlash2 is the drafter.
        drafting = "dflash2" if mtp == "dflash2" else None
        if drafting:
            mtp = None
        return Command(
            [
                sys.executable,
                "-I",
                Path(__file__).with_name(
                    "strata_native_server.py" if windows else "strata_server.py"
                ),
                *cli,
                *(["--"] if windows else []),
                *(["--data-dir", data] if local_only or windows or data != legacy else []),
                "--feed",
                f"{_RELEASES}/v{self.version}/strata-feed.json",
                *model_args,
                *(["--context", launch.context] if launch.context else []),
                "--port",
                launch.port,
                # Before Strata installs its probe, --gpu uses Windows order, not HIP order.
                *(
                    ["--set", f"HIP_VISIBLE_DEVICES={launch.gpu_ids[0]}"]
                    if launch.by_hip_index
                    else ["--gpu", ",".join(str(gpu) for gpu in launch.gpu_ids)]
                ),
                "--access",
                "local",
                "--tune",
                "skip",
                "--api-key-env",
                "STRATA_API_KEY",
                "--yes",
                "--no-tui",
                *(["--mtp", mtp] if mtp else []),
                *(["--drafting", drafting] if drafting else []),
                *(
                    ["--parallel", launch.options["parallel_requests"]]
                    if "parallel_requests" in launch.options
                    else []
                ),
            ],
            env = {**env, "STRATA_API_KEY": launch.key, "PYTHONIOENCODING": "utf-8"},
        )

    def owns_listener(self, workdir, port) -> bool:
        import psutil

        from .strata_native_server import listens
        try:
            record = json.loads((workdir / _LISTENER_FILE).read_text(encoding = "utf-8"))
            process = psutil.Process(int(record["pid"]))
            # A reused pid has another creation time.
            if process.create_time() != record["created"]:
                return False
            return listens(process, port)
        except (OSError, ValueError, KeyError, TypeError, psutil.Error):
            return False

    def download(self, line):
        found = _DOWNLOADED_GB.search(line)
        if found is None:
            return None
        done, total = (int(float(figure) * 1e9) for figure in found.groups())
        return (min(done, total), total) if total > 0 else None

    def progress(self, line):
        if self.download(line) is not None:
            return "downloading"
        # "Downloading the engine… 40%" is not the weights loading.
        if "loading" in line.lower().replace("downloading", ""):
            return "loading_weights"
        return None

    def ready(self, health, get) -> bool:
        return (
            isinstance(health, dict) and health.get("status") == "ok" and bool(health.get("loaded"))
        )

    def served_context(self, health, get) -> int:
        context = health.get("max_context") if isinstance(health, dict) else None
        return context if type(context) is int and context > 0 else 0

    def count_tokens(self, post, model, body) -> int:
        # Strata's Anthropic-shaped endpoint takes the system prompt as a field.
        messages = body.get("messages")
        if messages is None:
            messages = [{"role": "user", "content": body.get("prompt", "")}]
        system = "\n\n".join(
            m["content"]
            for m in messages
            if m.get("role") == "system" and isinstance(m.get("content"), str)
        )
        request = {
            "model": model,
            "messages": [_count_message(m) for m in messages if m.get("role") != "system"],
        }
        template = body.get("chat_template_kwargs") or {}
        if template.get("enable_thinking") is False:
            request["thinking"] = {"type": "disabled"}
        elif effort := template.get("reasoning_effort") or body.get("reasoning_effort"):
            request["output_config"] = {"effort": effort}
        elif template.get("enable_thinking"):
            request["thinking"] = {"type": "enabled"}
        if system:
            request["system"] = system
        if body.get("tools"):
            request["tools"] = [
                {
                    "name": tool["function"]["name"],
                    "description": tool["function"].get("description", ""),
                    "input_schema": tool["function"].get("parameters") or {"type": "object"},
                }
                for tool in body["tools"]
                if isinstance(tool, dict) and isinstance(tool.get("function"), dict)
            ]
        return int(post("/v1/messages/count_tokens", request)["input_tokens"])


register(Strata())
