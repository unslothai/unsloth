# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import re
import struct
import subprocess
import sys
from pathlib import Path

from .engine_specs import Command, INSTALLED_MARKER, Launch, ServerEngine, register

_LISTENER_FILE = "listener.json"
# "Downloading the model files: 12.3 of 66.4 GB"; SHA-256 checks print figures after "Checking".
_DOWNLOADED_GB = re.compile(r"^\s*Downloading\b.*?\b(\d+(?:\.\d+)?) of (\d+(?:\.\d+)?) GB\b")

_RELEASES = "https://github.com/Niko1221/Strata/releases/download"
# Release assets are mutable: pin the installers of `Strata.version`; each checks the rest itself.
_INSTALLER_SHA256 = {
    "install.sh": "d67f9fb21904dad2f19909452e67b79ba7f0fc93454b9447c3a02b91fc0002e4",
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


# Pins and canonical names from Strata 0.2.29's qwen4_family.GGUF_QUANTS.
_QWEN4_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
_GSQ_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
_QWEN4_SHARDS = {
    "UD-Q4_K_XL": (
        24_719_106_144,
        "c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8",
    ),
    "UD-IQ4_XS": (
        20_516_282_464,
        "513d029c8c267ee07c9d6742dd9958629bb73d4046604524ce3a6734b813120c",
    ),
    "UD-IQ3_XXS": (
        17_214_963_808,
        "5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb",
    ),
    # ISTA-DASLab's builds, at the files' 2026-12-07 revision (Qwen's new draft layer).
    "GSQ-RCO-IQ2_S": (
        13_386_391_840,
        "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11",
    ),
    "GSQ-RCO-IQ3_XXS": (
        15_537_914_144,
        "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033",
    ),
    "GSQ-RCO-IQ3_S": (
        16_613_949_728,
        "4177fa7433d4f4d98a079d2520ae85316151ed883b2a2f2fd1ab05d18c2d73c6",
    ),
}
_GSQ_BUILDS = ("GSQ-RCO-IQ2_S", "GSQ-RCO-IQ3_XXS", "GSQ-RCO-IQ3_S")
# ISTA ships each build as file 1 of 2: Strata reads Unsloth's Q8_0 table as file 2, under
# the name of its UD-Q6_K_XL shard. ISTA's ngram/ Q8_0 file holds the same bytes.
_GSQ_TABLE = (
    "Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf",
    21_760_487_616,
    "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
)
_GSQ_TABLE_SOURCES = (
    (_GSQ_REPO, "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"),
    *(
        (_QWEN4_REPO, f"{quant}/Qwen4-35B-A3B-{quant}-00002-of-00002.gguf")
        for quant in ("UD-Q6_K_XL", "UD-Q8_K_XL", "UD-Q6_K", "Q8_0")
    ),
)
_TABLE = (
    "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
    11_520_258_240,
    "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
)
_READER = (
    "mmproj-BF16.gguf",
    902_822_144,
    "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e",
)
_FAMILY = "qwen4-35b-a3b"
STRATA_CACHE_DIR = ".unsloth-strata"


def qwen4_catalog_build(model, gguf_file):
    """Only the official Hub selection may be resolved through Strata's signed catalog."""
    for build in _QWEN4_SHARDS:
        name = f"Qwen4-35B-A3B-{build}-00001-of-00002.gguf"
        if build in _GSQ_BUILDS:
            # ISTA keeps its builds at the repo root.
            if model == _GSQ_REPO and gguf_file == name:
                return build
        elif model == _QWEN4_REPO and gguf_file == f"{build}/{name}":
            return build
    return None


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


def _prepared_in(data: Path, env_path: Path, build: str) -> bool:
    # A prepared profile can outlive its download.
    profile = env_path / "share/strata/install" / f"strata-{_FAMILY}-{build.lower()}.json"
    try:
        args = json.loads(profile.read_text(encoding = "utf-8")).get("args")
        native = Path(args[args.index("--native") + 1])
        return native.is_absolute() and native.is_relative_to(data) and native.is_file()
    except (AttributeError, IndexError, OSError, TypeError, ValueError):
        return False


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
            builds = list(_QWEN4_SHARDS) if shared else [build]
            names = [f"Qwen4-35B-A3B-{b}-00001-of-00002.gguf" for b in builds]
            names += [_TABLE[0], _GSQ_TABLE[0], _READER[0]] if shared else []
            folder = models / _FAMILY
            suffixes = ("", ".part") if partial else ("",)
            if any((folder / (n + s)).is_file() for n in names for s in suffixes):
                return True
            return any(_prepared_in(data, env_path, b) for b in builds)
        return _has_model_data(data)
    except OSError:
        return False


def _link_catalog_file(source: Path, dest: Path, size: int, digest: str, cancelled) -> None:
    try:
        if dest.exists() or dest.with_name(dest.name + ".part").exists():
            return
        if not source.is_file() or source.stat().st_size != size:
            return
        source = source.resolve(strict = True)
        # Fail before hashing tens of GB where hard links cannot work (exFAT, across drives).
        probe = dest.with_name(dest.name + ".unsloth-link")
        dest.parent.mkdir(parents = True, exist_ok = True)
        probe.unlink(missing_ok = True)
        os.link(source, probe)
        probe.unlink()
        with source.open("rb") as f:
            sha = hashlib.sha256()
            for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
                if cancelled is not None and cancelled():
                    raise RuntimeError("Model load cancelled")
                sha.update(chunk)
        if sha.hexdigest() == digest:
            os.link(source, dest)  # never overwrites
    except FileExistsError:
        pass
    except OSError as exc:
        logging.getLogger(__name__).warning(
            "Unable to reuse cached Strata file %s (%s). Catalog setup may download it.",
            dest.name,
            type(exc).__name__,
        )


def _reuse_catalog_files(launch: Launch, gguf_file: str, build: str, data: Path) -> bool:
    from hub.utils.gguf import iter_hf_cache_snapshots
    from hub.utils.gguf_sources import cached_gguf_source_partial

    folder = data / "models" / _FAMILY
    model = launch.served_name
    if build in _GSQ_BUILDS:
        return _reuse_gsq_files(launch, gguf_file, build, folder)
    reused = False
    for snapshot in iter_hf_cache_snapshots(model, root = launch.hub_cache):
        first = snapshot / gguf_file
        second = first.with_name(first.name.replace("-00001-of-", "-00002-of-"))
        try:
            if (
                first.stat().st_size != _QWEN4_SHARDS[build][0]
                or second.stat().st_size != _TABLE[1]
                or cached_gguf_source_partial(model, build, snapshot)
            ):
                continue
        except OSError:
            continue
        _link_catalog_file(first, folder / first.name, *_QWEN4_SHARDS[build], launch.cancelled)
        _link_catalog_file(second, folder / _TABLE[0], *_TABLE[1:], launch.cancelled)
        for parent in (snapshot, first.parent):
            _link_catalog_file(
                parent / _READER[0], folder / _READER[0], *_READER[1:], launch.cancelled
            )
        have_first = (folder / first.name).is_file()
        have_table = (folder / _TABLE[0]).is_file()
        if have_first and have_table and (folder / _READER[0]).is_file():
            return True
        reused = reused or have_first or have_table
    return reused


def _reuse_gsq_files(launch: Launch, gguf_file: str, build: str, folder: Path) -> bool:
    """Links a cached GSQ-RCO file 1 and a cached copy of the Q8_0 table Strata pairs it with.
    The table is never in ISTA's quant files, so it may come from either repo."""
    from hub.utils.gguf import iter_hf_cache_snapshots

    for snapshot in iter_hf_cache_snapshots(launch.served_name, root = launch.hub_cache):
        _link_catalog_file(
            snapshot / gguf_file, folder / gguf_file, *_QWEN4_SHARDS[build], launch.cancelled
        )
    table = folder / _GSQ_TABLE[0]
    for repo, path in _GSQ_TABLE_SOURCES:
        for snapshot in iter_hf_cache_snapshots(repo, root = launch.hub_cache):
            if table.is_file():
                break
            _link_catalog_file(
                snapshot.joinpath(*path.split("/")), table, *_GSQ_TABLE[1:], launch.cancelled
            )
    return (folder / gguf_file).is_file() or table.is_file()


_FIRST_OF_TWO = re.compile(r"^(?P<stem>.+)-00001-of-00002\.gguf$", re.IGNORECASE)
_PLE_TENSOR = "per_layer_token_embd.weight"
# Studio's own file sets (a build's file 1 plus a table as file 2), one folder per build.
_OWN_SETS = "own"


def _tensor_shapes(path: Path, limit: int) -> list[tuple[str, tuple[int, ...]]] | None:
    """Names and shapes of a GGUF's tensors, or None when it has more than ``limit``."""
    from utils.models.gguf_metadata import _skip_gguf_value
    try:
        with open(path, "rb") as f:
            head = f.read(24)
            if len(head) < 24 or head[:4] != b"GGUF":
                return None
            _, count, kvs = struct.unpack_from("<IQQ", head, 4)
            if count > limit:
                return None
            for _ in range(kvs):
                (length,) = struct.unpack("<Q", f.read(8))
                f.seek(length, 1)
                (vtype,) = struct.unpack("<I", f.read(4))
                if not _skip_gguf_value(f, vtype):
                    return None
            shapes = []
            for _ in range(count):
                (length,) = struct.unpack("<Q", f.read(8))
                name = f.read(length).decode("utf-8", "replace")
                (dims,) = struct.unpack("<I", f.read(4))
                shapes.append((name, struct.unpack(f"<{dims}Q", f.read(8 * dims))))
                f.seek(12, 1)  # type and offset
            return shapes
    except (OSError, struct.error, ValueError):
        return None


# The table's rows are the n-gram heads' vocabularies, padded (to 512 rows in Qwen4's).
_TABLE_ROW_PADDING = 4096


def _missing_table(first: Path) -> tuple[tuple[int, int], int] | None:
    """``((width, rows), split.tensors.count)`` when ``first`` is file 1 of 2 and the absent
    file 2 can only be the n-gram table: file 1 holds every tensor of the set but one."""
    from utils.models.gguf_metadata import read_gguf_architecture, read_gguf_ints

    arch = read_gguf_architecture(str(first))
    if not arch:
        return None
    width_key = f"{arch}.embedding_length_per_layer_input"
    vocab_key = f"{arch}.ple.head_vocab_sizes"
    ints = read_gguf_ints(str(first), {"split.tensors.count", width_key, vocab_key})
    total, width, vocab = (ints.get(k) for k in ("split.tensors.count", width_key, vocab_key))
    try:
        with open(first, "rb") as f:
            (count,) = struct.unpack_from("<Q", f.read(16), 8)
    except (OSError, struct.error):
        return None
    if not (isinstance(total, int) and isinstance(width, int) and isinstance(vocab, list)):
        return None
    return ((width, sum(vocab)), total) if vocab and count == total - 1 else None


def _table_fits(path: Path, shape: tuple[int, int], total: int) -> bool:
    from utils.models.gguf_metadata import read_gguf_ints

    tensors = _tensor_shapes(path, 1)
    if not tensors or tensors[0][0] != _PLE_TENSOR or len(tensors[0][1]) != 2:
        return False
    width, rows = tensors[0][1]
    if width != shape[0] or not 0 <= rows - shape[1] < _TABLE_ROW_PADDING:
        return False
    return read_gguf_ints(str(path), {"split.tensors.count"}).get("split.tensors.count") == total


def _table_dirs(env_path: Path, hub_cache: Path | None) -> list[Path]:
    """Where Strata keeps the Qwen4 tables it downloaded for its catalog builds."""
    original = _original_data_dir(env_path, platform.system() == "Windows")
    dirs = [_saved_data_dir(env_path), original, original / "Strata-data"]
    dirs += [hub_cache / STRATA_CACHE_DIR] if hub_cache else []
    return [d / "models" / _FAMILY for d in dirs if d]


def _table_candidates(first: Path, hub_cache: Path | None, data_dirs: list[Path]):
    """GGUFs that may be ``first``'s table, largest (most precise) first: beside it, in its
    repo's snapshots, in the Qwen4 repos that publish one, and in Strata's own folders."""
    from hub.utils.gguf import iter_hf_cache_snapshots

    roots = [first.parent]
    snapshot = next((p for p in first.parents if p.parent.name == "snapshots"), None)
    if snapshot is not None:
        roots += sorted(snapshot.parent.iterdir())
    for repo in (_GSQ_REPO, _QWEN4_REPO):
        try:
            roots += list(iter_hf_cache_snapshots(repo, root = hub_cache))
        except Exception:  # noqa: BLE001 -- an unreadable cache only narrows the search
            continue
    roots += data_dirs
    found: dict[Path, int] = {}
    for root in roots:
        for folder, _dirs, names in os.walk(root):
            for name in names:
                path = Path(folder) / name
                if not name.lower().endswith(".gguf") or path == first:
                    continue
                try:
                    with open(path, "rb") as f:
                        head = f.read(24)
                    if head[:4] != b"GGUF" or struct.unpack_from("<Q", head, 8)[0] != 1:
                        continue
                    found.setdefault(path.resolve(), path.stat().st_size)
                except (OSError, struct.error):
                    continue
    return sorted(found, key = lambda p: (-found[p], str(p)))


def _prune_own_sets(root: Path, keep: Path) -> None:
    """Drops the folders whose build Hugging Face no longer holds: the link is their last copy."""
    try:
        folders = [f for f in root.iterdir() if f.is_dir() and f != keep]
    except OSError:
        return
    for folder in folders:
        firsts = list(folder.glob("*-00001-of-00002.gguf"))
        try:
            if firsts and all(f.stat().st_nlink > 1 for f in firsts):
                continue
            for path in folder.iterdir():
                path.unlink()
            folder.rmdir()
        except OSError:
            continue


def with_own_table(model_path: str, hub_cache: Path | None, data_dirs: list[Path]) -> str:
    """``model_path``, or the same build in a folder with its n-gram table beside it as file 2.

    ISTA-DASLab ships its Qwen4 builds as file 1 of 2 and keeps the table, shared by every
    build, apart; copies such as huihui-ai's have none. Strata reads the table as file 2 and
    refuses the set without it, so Studio links a cached table under that name.
    """
    first = Path(model_path)
    match = _FIRST_OF_TWO.match(first.name)
    if not match or not first.is_file():
        return model_path
    second = first.with_name(f"{match['stem']}-00002-of-00002.gguf")
    gap = None if second.exists() else _missing_table(first)
    if gap is None:
        return model_path
    table = next(
        (p for p in _table_candidates(first, hub_cache, data_dirs) if _table_fits(p, *gap)), None
    )
    if table is None:
        raise ValueError(
            f"{first.name} is file 1 of 2, and its n-gram table (file 2) is not on this computer. "
            f"Download the table (for Qwen4-35B-A3B: ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf from "
            f"{_GSQ_REPO}, or any {_QWEN4_REPO} quant, which ships one) and load again, or put "
            f"it beside {first.name} as {second.name}."
        )
    root = (hub_cache or first.parent) / STRATA_CACHE_DIR / _OWN_SETS
    folder = root / hashlib.sha256(str(first.resolve()).encode()).hexdigest()[:16]
    extras = [(p, p.name) for p in sorted(first.parent.glob("mmproj*.gguf"))]
    try:
        folder.mkdir(parents = True, exist_ok = True)
        for source, name in ((first, first.name), (table, second.name), *extras):
            dest = folder / name
            if dest.exists() and dest.samefile(source):
                continue
            dest.unlink(missing_ok = True)
            os.link(source.resolve(strict = True), dest)
    except OSError as exc:
        raise ValueError(
            f"{first.name} is file 1 of 2 and its n-gram table is cached, but Studio could not "
            f"put them together for Strata ({type(exc).__name__}; hard links need both on one "
            f"drive). Put the table beside {first.name} as {second.name} and load again."
        ) from exc
    _prune_own_sets(root, folder)
    return str(folder / first.name)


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
    "Strata needs the full Unsloth install. In the desktop app, open "
    "Settings > General > Install type > Upgrade to full install."
)


class Strata(ServerEngine):
    id = "strata"
    name = "Strata"
    version = "0.2.29"
    systems = ("Linux", "Windows")
    formats = ("gguf",)
    gpu_platforms = ("cuda", "rocm")
    exact_token_count = True
    # --gpu takes nvidia-smi rows (KFD order on AMD), and Strata masks its engine to them.
    sets_device_mask = True
    stop_timeout = 60.0
    fingerprint = ("/health", lambda body: body.get("service") == "strata")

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
            from utils.hf_cache_settings import get_hf_cache_paths

            hub_cache = Path(get_hf_cache_paths().hub_cache)
            # The launch links the same table, so the plan checks the set Strata will read.
            selected = Path(
                with_own_table(str(selected), hub_cache, _table_dirs(env_path, hub_cache))
            )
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
        saved = _saved_data_dir(launch.env_path)
        original = _original_data_dir(launch.env_path, windows)
        # Older Linux launches passed no --data-dir, so Strata used its saved setting.
        legacy = original if windows else saved or original
        catalog = build and not launch.model_path
        # Links must live on the cache's volume; they outlive the HF snapshot they came from.
        linked = launch.hub_cache / STRATA_CACHE_DIR if catalog and launch.hub_cache else None
        current_roots = (
            (legacy, saved, original, linked) if catalog else (legacy, launch.model_data_dir)
        )
        roots = [(d, launch.env_path) for d in current_roots if d]
        # Older env-* installs may own weights; finished downloads beat partial, ties go to this install.
        if launch.env_path.name.startswith("env-"):
            for prior in sorted(launch.env_path.parent.glob("env-*")):
                if (
                    prior == launch.env_path
                    or prior.is_symlink()
                    or not (prior / INSTALLED_MARKER).is_file()
                ):
                    continue
                for d in (_saved_data_dir(prior), _original_data_dir(prior, windows)):
                    if d:
                        roots.append((d, prior))
        roots = list(dict.fromkeys(roots))
        keep = next(
            (
                d
                for shared, partial in ((False, False), (False, True), (True, True))
                for d, owner in roots
                if _has_legacy_model(d, build if catalog else None, owner, shared, partial)
            ),
            None,
        )
        data = keep or launch.model_data_dir or legacy
        if catalog:
            model_args = ["--family", _FAMILY, "--model", build]
            if linked is not None and _reuse_catalog_files(
                launch, gguf_file, build, keep or linked
            ):
                data = keep or linked
        else:
            dirs = [launch.model_data_dir / "models" / _FAMILY] if launch.model_data_dir else []
            dirs += _table_dirs(launch.env_path, launch.hub_cache)
            model_args = ["--model-path", with_own_table(launch.model_path, launch.hub_cache, dirs)]
        return Command(
            [
                sys.executable,
                "-I",
                Path(__file__).with_name(
                    "strata_native_server.py" if windows else "strata_server.py"
                ),
                *cli,
                *(["--"] if windows else []),
                *(["--data-dir", data] if windows or data != legacy else []),
                "--feed",
                f"{_RELEASES}/v{self.version}/strata-feed.json",
                *model_args,
                "--context",
                launch.context,
                "--port",
                launch.port,
                "--gpu",
                ",".join(str(gpu) for gpu in launch.gpu_ids),
                "--access",
                "local",
                "--tune",
                "skip",
                "--api-key-env",
                "STRATA_API_KEY",
                "--yes",
                "--no-tui",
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
