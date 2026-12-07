# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Basalt: `.basalt` packs on NVIDIA Blackwell GPUs, with the experts that do not fit in VRAM in system RAM."""

from __future__ import annotations

import os
import platform
import struct
import sys
from pathlib import Path
from typing import Optional

from .engine_specs import Command, Launch, ServerEngine, register

_RELEASES = "https://github.com/jesdga95/basalt/releases/download"
# Release assets are mutable: pin every archive of `Basalt.version` (the release page lists these digests).
_ARCHIVE_SHA256 = {
    "basalt-v0.7.1-linux-x64.tar.gz": "fe705db232cc5c79ca892654d883a2350acd5d9d451d6326186e9e8f57dbb332",
    "basalt-v0.7.1-linux-arm64.tar.gz": "3107ab4d3bf323c0e22cd127d12a354bb54ff530709621ab65ec1f0b427a3dd9",
    "basalt-v0.7.1-windows-x64.zip": "bc39b60e2929ca274f693b7c7a76e988698a052a37c36f90765d9bac1aebe65c",
}
# (system, machine) -> the archive's platform suffix. The DGX Spark is Linux Arm64.
_HOSTS = {
    ("Linux", "x86_64"): "linux-x64.tar.gz",
    ("Linux", "aarch64"): "linux-arm64.tar.gz",
    ("Windows", "AMD64"): "windows-x64.zip",
}
# The archives hold no CUDA libraries: the CUDA 13 runtime and cuBLAS wheels the vLLM and SGLang locks pin.
CUDA_WHEELS = ("nvidia-cuda-runtime==13.0.96", "nvidia-cublas==13.1.1.3")
_CUDA_LIBRARIES = {
    "Linux": ("libcudart.so.13*", "libcublas.so.13*", "libcublasLt.so.13*"),
    "Windows": ("cudart64_13*.dll", "cublas64_13*.dll", "cublasLt64_13*.dll"),
}
_MIN_DRIVER = 580
_BLACKWELL = "Basalt requires an NVIDIA Blackwell GPU (compute capability 12.x: GeForce RTX 50 series, RTX PRO Blackwell or DGX Spark)"

# Downloads the archive, checks its digest and unpacks its one top directory as `basalt`, in a child process.
_FETCH = r"""
import hashlib, os, shutil, sys, tarfile, urllib.request, zipfile
url, digest, target = sys.argv[1], sys.argv[2], sys.argv[3]
archive = os.path.join(target, url.rsplit("/", 1)[-1])
sha = hashlib.sha256()
with urllib.request.urlopen(url, timeout = 120) as response, open(archive, "wb") as out:
    for chunk in iter(lambda: response.read(1 << 20), b""):
        sha.update(chunk)
        out.write(chunk)
if sha.hexdigest() != digest:
    os.remove(archive)
    sys.exit("The Basalt archive does not match its pinned checksum.")
print("Downloaded and verified", os.path.basename(archive))
unpacked = os.path.join(target, "unpacked")
if archive.endswith(".zip"):
    with zipfile.ZipFile(archive) as bundle:
        for name in bundle.namelist():
            parts = name.replace("\\", "/").split("/")
            if name.startswith(("/", "\\")) or ".." in parts or ":" in parts[0]:
                sys.exit("The Basalt archive holds an unsafe path: " + name)
        bundle.extractall(unpacked)
else:
    with tarfile.open(archive) as bundle:
        bundle.extractall(unpacked, filter = "data")
os.remove(archive)
tops = os.listdir(unpacked)
single = len(tops) == 1 and os.path.isdir(os.path.join(unpacked, tops[0]))
os.rename(os.path.join(unpacked, tops[0]) if single else unpacked, os.path.join(target, "basalt"))
shutil.rmtree(unpacked, ignore_errors = True)
print("Unpacked Basalt")
"""

# The pack layout: Basalt's include/basalt/core/model_format.hpp.
_MAGIC = b"BASALTMF"
_PACK_VERSION = 2
HEADER_BYTES = 64 << 10
_HEADER = struct.Struct("<8sIIQ40s")
_ENTRY = struct.Struct("<64sQQ32s16s")


def pack_sections(head: bytes) -> set:
    """The section names in a pack's first 64 KiB; ValueError for a file Basalt would refuse."""
    if len(head) < _HEADER.size:
        raise ValueError("This file is too short to be a Basalt pack.")
    magic, version, count, _, _ = _HEADER.unpack_from(head, 0)
    if magic != _MAGIC:
        raise ValueError("This file is not a Basalt pack (.basalt).")
    if version < _PACK_VERSION:
        raise ValueError(
            f"This is a version {version} Basalt pack and Basalt {Basalt.version} reads version "
            f"{_PACK_VERSION}. Convert it with Basalt's tools/migrations/basalt_v1_to_v2.py."
        )
    if version > _PACK_VERSION:
        raise ValueError(
            f"This Basalt pack (version {version}) needs a newer Basalt than {Basalt.version}."
        )
    if _HEADER.size + count * _ENTRY.size > min(len(head), HEADER_BYTES):
        raise ValueError("This Basalt pack's section table is damaged.")
    return {
        _ENTRY.unpack_from(head, _HEADER.size + i * _ENTRY.size)[0]
        .rstrip(b"\0")
        .decode("utf-8", "replace")
        for i in range(count)
    }


def _stem(name: str) -> str:
    return Path(name).name[: -len(".basalt")]


def choose_pack(sizes: dict, variant: Optional[str] = None) -> str:
    """The pack to load from {file name: bytes}: the named variant, the only pack, Basalt's own NVFP4 build
    (the smallest when there are several), else the quant Unsloth would pick from GGUFs of the same names."""
    packs = sorted(name for name in sizes if name.lower().endswith(".basalt"))
    if not packs:
        raise ValueError("No Basalt pack (.basalt file) was found for this model.")
    listed = ", ".join(_stem(name) for name in packs)
    if variant and variant.strip():
        wanted = variant.strip().lower()
        wanted = wanted[: -len(".basalt")] if wanted.endswith(".basalt") else wanted
        matches = [
            name
            for name in packs
            if _stem(name).lower() == wanted
            or _stem(name).lower().endswith("-" + wanted)
            or name.lower()[: -len(".basalt")] == wanted
        ]
        if len(matches) == 1:
            return matches[0]
        problem = "matches several Basalt packs" if matches else "is not one of the Basalt packs"
        raise ValueError(f"'{variant.strip()}' {problem} for this model. Choose one of: {listed}.")
    if len(packs) == 1:
        return packs[0]
    native = [name for name in packs if "nvfp4" in _stem(name).lower()]
    if native:
        return min(native, key = lambda name: (sizes.get(name) or 0, name))
    try:
        from hub.utils.gguf import pick_best_gguf

        as_gguf = {name[: -len(".basalt")] + ".gguf": name for name in packs}
        best = pick_best_gguf(list(as_gguf))
    except Exception:
        best = None
    return as_gguf[best] if best else packs[0]


def _read_head(path: Path) -> bytes:
    with open(path, "rb") as handle:
        return handle.read(HEADER_BYTES)


def hub_packs(repo: str, token, *, sizes: bool = True) -> dict:
    """{pack file: bytes} in a Hub repository."""
    from huggingface_hub import HfApi

    info = HfApi().model_info(repo, files_metadata = sizes, token = token)
    return {
        sibling.rfilename: getattr(sibling, "size", None) or 0
        for sibling in info.siblings or ()
        if sibling.rfilename.lower().endswith(".basalt")
    }


def hub_head(repo: str, filename: str, token) -> Optional[bytes]:
    """A Hub pack's first 64 KiB: from the cache when it was downloaded, else one ranged request; None if unreadable."""
    from huggingface_hub import hf_hub_url, try_to_load_from_cache

    try:
        from utils.hf_cache_settings import active_hf_hub_cache

        cache = active_hf_hub_cache()
    except Exception:
        cache = None
    cached = try_to_load_from_cache(repo, filename, cache_dir = cache)
    if isinstance(cached, str):
        return _read_head(Path(cached))
    import httpx
    from huggingface_hub.utils import build_hf_headers

    headers = {**build_hf_headers(token = token), "Range": f"bytes=0-{HEADER_BYTES - 1}"}
    try:
        with httpx.Client(follow_redirects = True, timeout = 30) as client:
            with client.stream("GET", hf_hub_url(repo, filename), headers = headers) as reply:
                if reply.status_code not in (200, 206):
                    return None
                head = b""
                # A server that ignores Range answers with the whole pack: stop after the header.
                for chunk in reply.iter_bytes():
                    head += chunk
                    if len(head) >= HEADER_BYTES:
                        break
                return head[:HEADER_BYTES]
    except httpx.HTTPError:
        return None


def library_directories(root: Path) -> list:
    """The folders of the CUDA runtime and cuBLAS that the engine's environment installed."""
    patterns = _CUDA_LIBRARIES["Windows" if platform.system() == "Windows" else "Linux"]
    found: list = []
    # Linux venvs can also reach site-packages through a lib64 alias: keep each real folder once.
    for packages in (root / ".venv").glob("[Ll]ib*/**/site-packages/nvidia"):
        for pattern in patterns:
            for library in sorted(packages.rglob(pattern)):
                if library.parent.resolve() not in found:
                    found.append(library.parent.resolve())
    return found


def library_environment(root: Path, base: Optional[dict] = None) -> dict:
    """PATH on Windows, LD_LIBRARY_PATH on Linux: the engine's CUDA libraries first, then `base`'s value."""
    name = "PATH" if platform.system() == "Windows" else "LD_LIBRARY_PATH"
    parts = [str(directory) for directory in library_directories(root)]
    if base and base.get(name):
        parts.append(base[name])
    return {name: os.pathsep.join(parts)} if parts else {}


class Basalt(ServerEngine):
    id = "basalt"
    name = "Basalt"
    version = "0.7.1"
    systems = ("Linux", "Windows")
    formats = ("basalt",)
    gpu_platforms = ("cuda",)
    exact_token_count = True
    # Freeing a large resident expert copy from page-locked RAM takes a while.
    stop_timeout = 30.0
    fingerprint = ("/health", lambda body: body.get("service") == "basalt")

    def support_reason(self, gpu_platform):
        if (platform.system(), platform.machine()) not in _HOSTS:
            return "Basalt runs on Linux x86_64, Linux Arm64 (DGX Spark) and Windows x64."
        if gpu_platform != "cuda":
            return f"{_BLACKWELL}."
        return None

    def check_gpus(self, rows):
        for row in rows:
            try:
                driver = int(str(row[0]).strip().split(".")[0])
                major = int(float(row[1]))
            except (ValueError, TypeError, IndexError):
                continue
            if major == 12 and driver >= _MIN_DRIVER:
                return None
        return f"{_BLACKWELL} and driver {_MIN_DRIVER} or newer."

    @staticmethod
    def archive() -> str:
        return f"basalt-v{Basalt.version}-{_HOSTS[(platform.system(), platform.machine())]}"

    @staticmethod
    def _root(env_path: Path) -> Path:
        return env_path / "basalt"

    @staticmethod
    def _python(root: Path) -> Path:
        windows = platform.system() == "Windows"
        return root / ".venv" / ("Scripts/python.exe" if windows else "bin/python")

    @staticmethod
    def _executable(root: Path) -> Path:
        return root / "bin" / ("basalt.exe" if platform.system() == "Windows" else "basalt")

    def install(self, env_path, run, progress):
        from .engine_install import _uv_executable, package_link_mode

        uv = _uv_executable()
        if uv is None:
            raise RuntimeError("uv is unavailable. Repair the Unsloth installation and retry.")
        archive = self.archive()
        progress("downloading", f"Downloading Basalt {self.version}")
        run(
            [
                sys.executable,
                "-I",
                "-c",
                _FETCH,
                f"{_RELEASES}/v{self.version}/{archive}",
                _ARCHIVE_SHA256[archive],
                env_path,
            ]
        )
        root = self._root(env_path)
        # `basalt serve` runs its server from the .venv beside bin/.
        progress("creating", "Creating the engine environment")
        run([uv, "venv", "--python", "3.12", root / ".venv"])
        progress("installing", "Installing Basalt's server and the CUDA 13 runtime")
        run(
            [
                uv,
                "pip",
                "install",
                "--link-mode",
                package_link_mode(env_path),
                "--python",
                self._python(root),
                "-r",
                root / "requirements.txt",
                *CUDA_WHEELS,
            ]
        )
        progress("checking", "Checking the installed engine")
        run([self._executable(root), "--version"], env = library_environment(root, os.environ))

    def hub_format(self, repo, token):
        try:
            return "basalt" if hub_packs(repo, token, sizes = False) else None
        except Exception:
            return None

    def model_options(self, model_dir, config, token, variant):
        if model_dir is not None and model_dir.is_file():
            pack, head = model_dir.name, _read_head(model_dir)
        elif model_dir is not None:
            pack = choose_pack({p.name: p.stat().st_size for p in model_dir.glob("*.basalt")}, variant)
            head = _read_head(model_dir / pack)
        else:
            pack = choose_pack(hub_packs(config.identifier, token), variant)
            head = hub_head(config.identifier, pack, token)
        # An unreadable remote header leaves images off; the download that follows reports the failure.
        sections = pack_sections(head) if head is not None else set()
        return {"model_file": pack, "is_vision": "vision/mmproj" in sections}

    def command(self, launch: Launch) -> Command:
        root = self._root(launch.env_path)
        model = Path(launch.model_path)
        if model.is_dir():
            model = model / (
                launch.options.get("model_file")
                or choose_pack({p.name: p.stat().st_size for p in model.glob("*.basalt")})
            )
        # The key stays out of argv: Basalt reads it from the first line of a private file.
        key_file = launch.workdir / "api-key"
        key_file.touch(mode = 0o600)
        key_file.write_text(launch.key + "\n", encoding = "utf-8")
        cards = [str(gpu) for gpu in launch.gpu_ids] or ["0"]
        return Command(
            [
                self._executable(root),
                "serve",
                "--model",
                model,
                "--alias",
                launch.served_name,
                "--host",
                "127.0.0.1",
                "--port",
                launch.port,
                "--api-key-file",
                key_file,
                "--max-context",
                launch.context,
                "--gpu",
                ",".join(cards),
                # Peer is the mode every Basalt model takes: the first card runs every layer, the others help.
                *(["--gpu-mode", "peer"] if len(cards) > 1 else []),
                *(["--vision", "dynamic"] if launch.options.get("is_vision") else []),
            ],
            env = library_environment(root),
            cwd = str(launch.workdir),
        )

    def ready(self, health, get) -> bool:
        # /health answers while the weights load; `loaded` turns true once requests can run.
        return (
            isinstance(health, dict) and health.get("status") == "ok" and bool(health.get("loaded"))
        )

    def count_tokens(self, post, model, body) -> int:
        # Basalt forks Strata and keeps its Anthropic-shaped counter (imported here: registration order stays).
        from .engine_strata import Strata

        return Strata.count_tokens(self, post, model, body)


register(Basalt())
