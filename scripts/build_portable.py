#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Builds the portable archives of one system, on that system. Needs uv, and Rust except on Linux.

    python scripts/build_portable.py make linux-x64-vulkan linux-x64-cuda --work work \
        --version 0.1.942-beta --unsloth unsloth==2026.12.16
    python scripts/build_portable.py pack --work work --desktop desktop --out dist

A release makes and signs the folders while it still compiles the desktop app (release-portable.yml).

<top>/app/<build>/ holds a Python with the chat-only install, llama.cpp, whisper.cpp and the desktop
app of studio/src-tauri, which finds out at the start that it is in a portable build.
See studio/backend/utils/portable.py for how it runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import plistlib
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SOURCE = REPO / "studio" / "portable"
ICONS = REPO / "studio" / "src-tauri" / "icons"
WINDOWS = os.name == "nt"
# Shorter on Windows, where the length of a path matters.
TOP = "Unsloth" if WINDOWS else "unsloth-portable"
TARGETS = {
    "linux-x64-vulkan": ("Linux", "x86_64"),
    "linux-x64-cuda": ("Linux", "x86_64"),
    "windows-x64-vulkan": ("Windows", "AMD64"),
    "windows-x64-cuda": ("Windows", "AMD64"),
    "macos-arm64-metal": ("Darwin", "arm64"),
}
# GitHub refuses a release file of 2 GiB.
MAX_ARCHIVE_BYTES = 1900 * 1024**2
# Windows opens paths of up to 259 characters. This leaves 84 for the folder people unpack into, such
# as C:\Users\<name>\Downloads\ and the folder of the archive's name that Explorer adds.
MAX_MEMBER_PATH = 175
# For training and for PyTorch, and with the longest paths of all.
UNUSED = (
    "diffusers/pipelines/deprecated",
    "studio/backend/core/inference/rocm_gemm_tables",
    "studio/backend/core/inference/rocm_miopen_db",
    "studio/backend/plugins",
)
DESKTOP_PROGRAMS = {
    "linux-x64": "AppRun",
    "windows-x64": "Unsloth.exe",
    "macos-arm64": "Unsloth.app/Contents/MacOS/unsloth-studio",
}
EMBEDDER = ("unsloth/bge-small-en-v1.5-GGUF", "F16")
VSWHERE = r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"

# Ubuntu 22.04, the oldest system that the llama.cpp builds run on.
MAX_GLIBC = 35
# From glibc, the C++ runtime and the graphics driver.
SYSTEM_LIBRARIES = {
    "ld-linux-x86-64.so.2", "libc.so.6", "libm.so.6", "libdl.so.2", "libpthread.so.0", "librt.so.1",
    "libstdc++.so.6", "libgcc_s.so.1", "libcuda.so.1", "libvulkan.so.1",
}  # fmt: skip

EXTERNALLY_MANAGED = """[externally-managed]
Error=This Python belongs to an Unsloth portable build, which is only replaced as a whole.
 To add packages, create a virtual environment outside this folder.
"""

# The real installers choose, download, check and record the engines. Only the look at this
# computer's GPU is replaced, since the build machine is not the one that runs the archive.
INSTALL_ENGINES = """
import dataclasses, sys
from pathlib import Path

import studio
sys.path.insert(0, studio.__path__[0])
import install_llama_prebuilt as llama
import install_whisper_prebuilt as whisper

backend, app = sys.argv[1], Path(sys.argv[2])
cuda = backend == "cuda"
host = dataclasses.replace(
    llama.detect_host(),
    nvidia_smi = None,
    driver_cuda_version = (13, 0) if cuda else None,
    compute_caps = [],
    physical_compute_caps = [],
    visible_cuda_devices = None,
    has_physical_nvidia = cuda,
    has_usable_nvidia = cuda,
    has_rocm = False,
    has_intel_gpu = False,
    has_amd_gpu_without_rocm = False,
    rocm_gfx_target = None,
    rocm_gfx_targets = [],
    macos_version = (14, 0) if sys.platform == "darwin" else None,
)
llama.detect_host = whisper.llama_detect_host = lambda **_: host
# Lists the devices with the new llama-server, which finds none here.
llama._listed_gpu_device_check = lambda *_: None
if cuda:
    # The installer takes the CUDA of the build machine when there is one, and it would stay behind.
    kind = "windows-cuda" if sys.platform == "win32" else "linux-cuda"
    if not llama._install_cuda_runtime_wheels(llama._CUDA_RUNTIME_WHEELS[kind, 13]):
        raise SystemExit("Could not install the CUDA runtime.")
sys.argv = ["install_llama_prebuilt.py", "--install-dir", str(app / "llama.cpp")]
sys.argv += ["--llama-backend", {"metal": "auto"}.get(backend, backend)]
if code := llama.main():
    raise SystemExit(code)
sys.argv = ["install_whisper_prebuilt.py", "--install-dir", str(app / "whisper.cpp")]
raise SystemExit(whisper.main())
"""


def log(text: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush = True)


def fetch(kind: str, system: str, cache: Path) -> Path:
    pins = json.loads((SOURCE / "pins.json").read_text(encoding = "utf-8"))[kind]
    name, expected = pins["files"][system]
    target = cache / name
    if not target.is_file():
        log(f"Downloading {name}")
        partial = target.with_name(name + ".partial")
        url = pins["url"].format(file = name.replace("+", "%2B"))
        with urllib.request.urlopen(url, timeout = 120) as response, open(partial, "wb") as handle:
            shutil.copyfileobj(response, handle, 1024 * 1024)
        partial.replace(target)
    actual = hashlib.sha256(target.read_bytes()).hexdigest()
    if actual != expected:
        target.unlink()
        raise SystemExit(f"{name}: expected sha256 {expected}, got {actual}")
    return target


class Build:
    def __init__(self, args: argparse.Namespace, target: str, version: str) -> None:
        self.args = args
        self.target, self.version = target, version
        self.work = work = args.work
        self.system, self.backend = target.rsplit("-", 1)
        self.name = f"{version}-{self.backend}"
        self.top = work / target / TOP
        self.app = self.top / "app" / self.name
        self.prefix = self.app / "python"
        self.python = self.prefix / ("python.exe" if WINDOWS else "bin/python3")
        home = work / "home"
        home.mkdir(exist_ok = True)
        # Nothing of the build machine: not its uv settings, its site-packages or its tokens.
        keep = {"PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "GITHUB_TOKEN", "GH_TOKEN"}
        self.env = {key: value for key, value in os.environ.items() if key.upper() in keep} | {
            "HOME": str(home),
            "USERPROFILE": str(home),
            "LOCALAPPDATA": str(home),
            "APPDATA": str(home),
            "TMPDIR": str(work),
            "TEMP": str(work),
            "TMP": str(work),
            "UV_CACHE_DIR": str(work / "cache" / "uv"),
            "UV_LINK_MODE": "copy",
            "UV_BREAK_SYSTEM_PACKAGES": "1",
            "PIP_BREAK_SYSTEM_PACKAGES": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONUTF8": "1",
            "UNSLOTH_NO_TORCH": "1",
            "SKIP_STUDIO_BASE": "1",
            "UNSLOTH_HOME": str(home / "unsloth"),
        }

    def run(self, *command: object, **env: object) -> None:
        subprocess.run(
            [str(part) for part in command],
            env = self.env | {name: str(value) for name, value in env.items()},
            cwd = self.work,
            check = True,
        )

    def uv(self, *arguments: object) -> None:
        self.run(self.args.uv, "pip", "install", "--python", self.python, *arguments)

    def site(self) -> Path:
        found = [*self.prefix.glob("lib/python3*/site-packages"), self.prefix / "Lib/site-packages"]
        return next(path for path in found if path.is_dir())

    def install_python(self) -> None:
        self.app.mkdir(parents = True)
        with tarfile.open(fetch("python", self.system, self.work / "cache")) as archive:
            archive.extractall(self.app, filter = "tar")
        # The same steps as install.sh --no-torch.
        log("Installing the chat-only packages")
        self.uv("--no-deps", self.args.unsloth, "unsloth-zoo")
        self.uv("pydantic")
        requirements = self.site() / "studio" / "backend" / "requirements"
        self.uv("--no-deps", "-r", requirements / "no-torch-runtime.txt")
        self.run(self.python, "-s", self.site() / "studio" / "install_python_stack.py")
        self.run(self.python, "-s", self.site() / "studio" / "install_hnsw_prebuilt.py", "--strict")

    def copy_python(self, other: Build) -> None:
        """All that differs between the archives of a system is the engines."""
        log(f"Copying the packages of {other.name}")
        engines = shutil.ignore_patterns("llama.cpp", "portable.json")
        shutil.copytree(other.app, self.app, symlinks = True, ignore = engines)

    def install_engines(self) -> None:
        log(f"Installing llama.cpp and whisper.cpp ({self.backend})")
        # whisper.cpp uses the libraries of the llama.cpp in this variable.
        self.run(
            self.python, "-s", "-c", INSTALL_ENGINES, self.backend, self.app,
            UNSLOTH_LLAMA_CPP_PATH = self.app / "llama.cpp",
        )  # fmt: skip
        self.merge_whisper()
        if WINDOWS:
            self.add_vc_runtime()
        elif sys.platform == "linux":
            for name in ("libssl.so.3", "libcrypto.so.3"):
                shutil.copyfile(self.args.openssl / name, self.app / "llama.cpp/build/bin" / name)

    def add_vc_runtime(self) -> None:
        """A new Windows does not have these libraries, and llama.cpp and some wheels need them."""
        found = subprocess.run(
            [VSWHERE, "-products", "*", "-find", r"VC\Redist\MSVC\*\x64\*.CRT\msvcp140.dll"],
            capture_output = True, text = True, check = True,
        ).stdout.splitlines()  # fmt: skip
        # The newest: programs made with current tools crash on an msvcp140.dll from before 14.40.
        folders = {
            tuple(map(int, p.parents[2].name.split("."))): p.parents[1] for p in map(Path, found)
        }
        if not folders or max(folders) < (14, 40):
            raise SystemExit(f"No current Visual C++ runtime on this computer: {found}")
        x64 = folders[max(folders)]
        log(f"Visual C++ runtime from {x64}")
        for library in (*x64.glob("*.CRT/*.dll"), *x64.glob("*.OpenMP/vcomp140.dll")):
            for folder in (self.app / "llama.cpp" / "build" / "bin" / "Release", self.prefix):
                shutil.copyfile(library, folder / library.name)

    def merge_whisper(self) -> None:
        """One folder for both: apart, each needs its own copy of the ggml libraries (0.5 GB of CUDA)."""
        llama, whisper = self.app / "llama.cpp", self.app / "whisper.cpp"
        inside = "build/bin/Release" if WINDOWS else "build/bin"
        for path in (whisper / inside).iterdir():
            if "whisper" in path.name:
                path.replace(llama / inside / path.name)
        for path in whisper.iterdir():
            if path.is_file():
                path.replace(llama / path.name)
        shutil.rmtree(whisper)
        if WINDOWS:
            return
        # The version-less names of a library arrive as copies.
        first: dict[str, Path] = {}
        for path in sorted((llama / inside).glob("*.so*"), key = lambda path: -len(path.name)):
            if path.is_symlink():
                continue
            original = first.setdefault(hashlib.sha256(path.read_bytes()).hexdigest(), path)
            if original != path:
                path.unlink()
                path.symlink_to(original.name)

    def install_embedder(self) -> None:
        log("Downloading the document search model")
        repo, variant = EMBEDDER
        code = (
            "import sys; from huggingface_hub import HfApi, hf_hub_download as get\n"
            "repo, variant, out = sys.argv[1:]\n"
            "info = HfApi().model_info(repo)\n"
            "name, = [f.rfilename for f in info.siblings if f.rfilename.lower().endswith(variant.lower() + '.gguf')]\n"
            "get(repo, name, revision = info.sha, local_dir = f'{out}/snapshots/{info.sha}')\n"
            "open(f'{out}/ref', 'w').write(info.sha)\n"
        )
        folder = self.app / "seed" / "hub" / f"models--{repo.replace('/', '--')}"
        folder.mkdir(parents = True)
        self.run(self.python, "-s", "-c", code, repo, variant, folder)
        (folder / "refs").mkdir()
        (folder / "ref").rename(folder / "refs" / "main")
        for leftover in folder.glob("snapshots/*/.cache"):
            shutil.rmtree(leftover)

    def install_launchers(self) -> None:
        log("Adding the launchers")
        self.write(self.top / "README.txt", SOURCE / "README.txt", "\r\n" if WINDOWS else "\n")
        for name in ("LICENSE", "studio/LICENSE.AGPL-3.0"):
            shutil.copyfile(REPO / name, self.app / Path(name).name)
        if WINDOWS:
            self.write(self.top / "unsloth-cli.bat", SOURCE / "unsloth-cli.bat", "\r\n")
            self.compile_launcher(self.top / "Unsloth.exe")
            return
        self.write(self.top / "unsloth", SOURCE / "unsloth")
        self.write(self.app / "launch", SOURCE / "launch")
        if self.system == "macos-arm64":
            contents = self.top / "Unsloth.app" / "Contents"
            for name in ("MacOS", "Resources"):
                (contents / name).mkdir(parents = True)
            self.compile_launcher(contents / "MacOS" / "Unsloth")
            shutil.copyfile(ICONS / "icon.icns", contents / "Resources" / "icon.icns")
            with open(contents / "Info.plist", "wb") as handle:
                plistlib.dump(
                    {
                        "CFBundleExecutable": "Unsloth",
                        "CFBundleIconFile": "icon",
                        "CFBundleIdentifier": "ai.unsloth.portable.launcher",
                        "CFBundleName": "Unsloth",
                        "CFBundlePackageType": "APPL",
                        "CFBundleShortVersionString": self.version.partition("-")[0],
                        "LSMinimumSystemVersion": "15.0",
                        # Only the app that it opens has an icon in the Dock.
                        "LSUIElement": True,
                    },
                    handle,
                )

    def compile_launcher(self, target: Path) -> None:
        command = ["rustc", "--edition=2021", "-O", "-C", "strip=symbols"]
        if WINDOWS:
            kits = Path(r"C:\Program Files (x86)\Windows Kits\10\bin").glob("10.*/x64/rc.exe")
            script, icon = self.work / "launcher.rc", self.work / "launcher.res"
            script.write_text(f'1 ICON "{(ICONS / "icon.ico").as_posix()}"\n', encoding = "utf-8")
            subprocess.run([max(kits), "/nologo", "/fo", icon, script], check = True)
            # Without the C runtime of the computer, which a new Windows does not have.
            command += ["-C", "target-feature=+crt-static", "-C", f"link-arg={icon}"]
        command += ["-o", str(target), str(SOURCE / "launcher.rs")]
        # Rust finds its toolchain in the home folder, which the other steps do not see.
        env = {**os.environ, "MACOSX_DEPLOYMENT_TARGET": "15.0"}
        subprocess.run(command, env = env, cwd = self.work, check = True)

    def install_desktop(self) -> None:
        log("Adding the desktop app")
        target = self.app / "desktop"
        shutil.copytree(self.args.desktop, target, symlinks = True)
        program = target / DESKTOP_PROGRAMS[self.system]
        if not program.is_file():
            raise SystemExit(f"{self.args.desktop} is not a desktop app: no {program.name}")

    @staticmethod
    def write(
        target: Path,
        source: Path,
        newline: str = "\n",
    ) -> None:
        text = source.read_text(encoding = "utf-8")
        target.write_text(text, encoding = "utf-8", newline = newline)
        if source.suffix != ".txt":
            target.chmod(0o755)

    def tidy(self, first: bool) -> None:
        log("Removing what the build does not need")
        # Console scripts hold this machine's path to Python; the launcher runs modules instead.
        scripts = self.prefix / ("Scripts" if WINDOWS else "bin")
        for path in scripts.iterdir() if scripts.is_dir() else ():
            if WINDOWS or not path.name.startswith("python") or path.name.endswith("-config"):
                path.unlink() if not path.is_dir() else shutil.rmtree(path)
        for path in self.prefix.glob("unsloth_install_*.lock"):
            path.unlink()
        # The sources and converters next to the binaries are for exporting a trained model.
        keep = {"build", "licenses", "LICENSE", "THIRD_PARTY_LICENSES.txt"}
        for path in (self.app / "llama.cpp").iterdir():
            if path.name in keep or path.name.startswith(("llama-", "UNSLOTH_")):
                continue
            shutil.rmtree(path) if path.is_dir() and not path.is_symlink() else path.unlink()
        for path in self.app.glob(".*"):
            shutil.rmtree(path) if path.is_dir() else path.unlink()
        # A folder that is not there was renamed, unless this is a copy of a tidy build.
        for name in UNUSED if first else ():
            shutil.rmtree(self.site() / name)
        # "studio verify-install" looks for every recorded file.
        unused = tuple(f"{name}/" for name in UNUSED)
        for record in self.site().glob("*.dist-info/RECORD"):
            lines = record.read_text(encoding = "utf-8").splitlines(keepends = True)
            kept = [line for line in lines if not line.lstrip('"').startswith(unused)]
            if len(kept) != len(lines):
                record.write_text("".join(kept), encoding = "utf-8", newline = "\n")
        for path in self.app.rglob("__pycache__"):
            shutil.rmtree(path)
        # unchecked-hash: unpacking and copying change file times, which would void the usual kind.
        self.run(
            self.python, "-s", "-m", "compileall", "-q", "-j", "0", "-s", self.prefix, "-p", "",
            "--invalidation-mode", "unchecked-hash", self.site().parent,
        )  # fmt: skip
        stdlib = self.site().parent
        if WINDOWS:
            # Python compiles the source in memory when the compiled file is missing.
            for path in self.prefix.rglob("*.pyc"):
                if len(path.relative_to(self.top.parent).as_posix()) > MAX_MEMBER_PATH:
                    path.unlink()
        (stdlib / "EXTERNALLY-MANAGED").write_text(EXTERNALLY_MANAGED, encoding = "utf-8")

    def mark(self) -> None:
        marker = {
            "version": self.version,
            "target": self.target,
            "asset": self.archive_name("{version}"),
            "repo": self.args.repo,
        }
        text = json.dumps(marker, indent = 2) + "\n"
        (self.app / "portable.json").write_text(text, encoding = "utf-8")
        current = self.top / "app" / "current.txt"
        current.write_text(self.name + "\n", encoding = "utf-8", newline = "\n")

    def archive_name(self, version: str) -> str:
        extension = {"windows-x64": "zip", "macos-arm64": "dmg"}.get(self.system, "tar.gz")
        return f"unsloth-portable-{version}-{self.target}.{extension}"

    def check(self) -> None:
        log("Checking the folder")
        files = [path for path in self.top.rglob("*") if path.is_symlink() or not path.is_dir()]
        longest = max((path.relative_to(self.top.parent).as_posix() for path in files), key = len)
        log(f"{len(files)} files, longest path {len(longest)}: {longest}")
        if WINDOWS and len(longest) > MAX_MEMBER_PATH:
            raise SystemExit(f"This path is too long to unpack on Windows: {longest}")
        for path in files:
            if path.is_symlink():
                target = Path(os.path.normpath(path.parent / os.readlink(path)))
                if os.path.isabs(os.readlink(path)) or not target.is_relative_to(self.app):
                    raise SystemExit(f"{path} links outside the folder: {os.readlink(path)}")
                if not target.exists():
                    raise SystemExit(f"{path} links to a missing file")
        for name in ("llama-server", "whisper-server"):
            if not any((self.app / "llama.cpp" / "build").rglob(f"{name}*")):
                raise SystemExit(f"{name} is missing")
        if sys.platform == "linux":
            self.check_libraries()

    def check_libraries(self) -> None:
        """A library that only the build machine has is silent otherwise: llama.cpp falls back to the CPU."""
        provided = {path.name for path in self.app.rglob("*.so*")}
        for path in (self.app / "llama.cpp" / "build" / "bin").iterdir():
            if path.is_symlink():
                continue
            headers = subprocess.run(
                ["readelf", "-dV", path], capture_output = True, text = True
            ).stdout
            needed = set(re.findall(r"\(NEEDED\).*\[(.+)\]", headers))
            if missing := needed - provided - SYSTEM_LIBRARIES:
                raise SystemExit(
                    f"{path.name} needs {sorted(missing)}, which the build does not have"
                )
            glibc = max(
                (int(minor) for minor in re.findall(r"\bGLIBC_2\.(\d+)", headers)), default = 0
            )
            if glibc > MAX_GLIBC:
                raise SystemExit(f"{path.name} needs glibc 2.{glibc}: build on Ubuntu 22.04")

    def pack(self) -> Path:
        self.args.out.mkdir(parents = True, exist_ok = True)
        target = self.args.out / self.archive_name(self.version)
        log(f"Packing {target.name}")
        if target.suffix == ".zip":
            with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel = 6) as archive:
                for path in sorted(self.top.rglob("*")):
                    archive.write(path, path.relative_to(self.top.parent))
        elif target.suffix == ".dmg":
            make_disk_image(self.top.parent, target)
        else:

            def anonymous(member: tarfile.TarInfo) -> tarfile.TarInfo:
                member.uid = member.gid = 0
                member.uname = member.gname = ""
                return member

            with tarfile.open(target, "w:gz", compresslevel = 6, dereference = False) as archive:
                # A second name for the same file is stored again: an update moves each member.
                archive.inodes = _Never()
                archive.add(self.top, TOP, filter = anonymous)
        size = target.stat().st_size
        log(f"{target.name}: {size / 1024**2:.0f} MiB")
        if size > MAX_ARCHIVE_BYTES:
            raise SystemExit("The archive is too large for a GitHub release.")
        return target


def make_disk_image(folder: Path, target: Path, *options: str) -> None:
    """An APFS image of these files, which is the default, is twice as large as one of HFS+."""
    command = ["hdiutil", "create", "-volname", "Unsloth", "-srcfolder", folder]
    command += [*(options or ("-fs", "HFS+", "-format", "ULMO")), "-ov", target]
    for attempt in range(1, 6):
        # "Resource busy" when another program looks at the new disk.
        if subprocess.run(command).returncode == 0:
            return
        time.sleep(5 * attempt)
    raise SystemExit("Could not make the disk image.")


class _Never(dict):
    """tarfile writes a hard link for an inode it finds here."""

    def __contains__(self, _key: object) -> bool:
        return False

    def __setitem__(self, _key: object, _value: object) -> None:
        pass


def make(args: argparse.Namespace) -> None:
    if any((platform.system(), platform.machine()) != TARGETS[name] for name in args.targets):
        raise SystemExit(f"This computer cannot build {' '.join(args.targets)}.")
    if Path(args.unsloth).suffix == ".whl":
        args.unsloth = str(Path(args.unsloth).resolve(strict = True))
    (args.work / "cache").mkdir(parents = True, exist_ok = True)
    first = None
    for target in args.targets:
        build = Build(args, target, args.version)
        if first:
            build.copy_python(first)
            build.install_engines()
        else:
            build.install_python()
            build.install_engines()
            build.install_embedder()
        build.install_launchers()
        build.tidy(first is None)
        build.mark()
        first = first or build


def pack(args: argparse.Namespace) -> None:
    args.desktop = args.desktop.resolve(strict = True)
    args.out = args.out.resolve()
    for marker in sorted(args.work.glob("*/*/app/*/portable.json")):
        made = json.loads(marker.read_text(encoding = "utf-8"))
        build = Build(args, made["target"], made["version"])
        build.install_desktop()
        build.check()
        build.pack()


def main() -> None:
    parser = argparse.ArgumentParser(
        description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required = True)
    command = commands.add_parser("make", help = "make the folders, without the desktop app")
    command.set_defaults(run = make)
    command.add_argument("targets", nargs = "+", choices = TARGETS, metavar = "target")
    command.add_argument("--version", required = True, help = "release version without the v")
    command.add_argument("--unsloth", required = True, help = "wheel path or unsloth==<version>")
    command.add_argument("--repo", default = "unslothai/unsloth", help = "where updates come from")
    command.add_argument(
        "--openssl", type = Path, default = Path("/usr/lib/x86_64-linux-gnu"),
        help = "Linux: folder with the libssl.so.3 and libcrypto.so.3 to include",
    )  # fmt: skip
    command.add_argument("--uv", default = shutil.which("uv"), required = not shutil.which("uv"))
    command = commands.add_parser("pack", help = "add the desktop app and write the archives")
    command.set_defaults(run = pack)
    command.add_argument(
        "--desktop", type = Path, required = True,
        help = "folder with the built desktop app: the AppDir, Unsloth.exe or Unsloth.app",
    )  # fmt: skip
    command.add_argument("--out", type = Path, default = Path("dist"))
    for command in commands.choices.values():
        command.add_argument(
            "--work", type = Path, required = True,
            help = "folder of both steps. Short on Windows, where paths end at 260 characters",
        )  # fmt: skip
    args = parser.parse_args()
    args.work = args.work.resolve()
    args.run(args)


if __name__ == "__main__":
    main()
