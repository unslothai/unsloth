"""Build both distributions from this source tree using the selected CPython/Torch/CANN/PTO-ISA SDKs."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

parser = argparse.ArgumentParser()
parser.add_argument("--out", type = Path, required = True)
parser.add_argument("--cann", type = Path, required = True)
parser.add_argument("--pto-isa", type = Path, required = True)
parser.add_argument("--sysroot", type = Path, required = True)
parser.add_argument("--cxx", required = True)
parser.add_argument(
    "--frontend-python",
    default = sys.executable,
    help = "use setuptools 84 for the byte-reproducible owned.4 frontend",
)
args = parser.parse_args()
root = Path(__file__).resolve().parent
out = args.out.resolve()
out.mkdir(exist_ok = False)
logs = out / "logs"
logs.mkdir()
wheels = out / "wheels"
wheels.mkdir()
env = os.environ.copy()
env.setdefault("SOURCE_DATE_EPOCH", "1795996800")
for key in ("CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH", "CPATH", "LD_PRELOAD"):
    env.pop(key, None)


def run(
    cmd,
    log,
    *,
    environment = env,
):
    with (logs / log).open("x") as stream:
        done = subprocess.run(
            list(map(str, cmd)), env = environment, stdout = stream, stderr = subprocess.STDOUT
        )
    if done.returncode:
        raise RuntimeError(f"{log} failed with exit status {done.returncode}; see {logs/log}")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wheel(project, python, epoch):
    raw = out / (project.name + "-raw-wheel")
    raw.mkdir()
    run(
        [
            python,
            "-m",
            "pip",
            "--disable-pip-version-check",
            "wheel",
            "--no-index",
            "--no-deps",
            "--no-build-isolation",
            "--no-cache-dir",
            "-w",
            raw,
            project,
        ],
        project.name + "-wheel.log",
        environment = dict(env, SOURCE_DATE_EPOCH = str(epoch)),
    )
    (artifact,) = list(raw.glob("*.whl"))
    return artifact


front = out / "frontend"
shutil.copytree(root / "frontend", front)
# The original release compiled four source files before producing its metadata.
# The two ZIP dates are packaging provenance independent of the module contents.
source_epoch = 1795979082
metadata_epoch = 1795979208
front_wheel = wheel(front, args.frontend_python, metadata_epoch)
with ZipFile(front_wheel) as archive, ZipFile(wheels / front_wheel.name, "w") as final:
    for entry in archive.infolist():
        data = archive.read(entry)
        if entry.filename.endswith(".py"):
            entry.date_time = datetime.fromtimestamp(source_epoch, timezone.utc).timetuple()[:6]
        final.writestr(entry, data)
backend = out / "backend"
shutil.copytree(root / "backend", backend)
entry = backend / "src/unsloth_pto_backend/entry"
host = out / "host"
run(
    [
        sys.executable,
        "-I",
        "-B",
        root / "native/host/build.py",
        "--out",
        host,
        "--cann",
        args.cann,
        "--sysroot",
        args.sysroot,
        "--cxx",
        args.cxx,
    ],
    "host.log",
)
host_libs = json.loads((host / "relink.json").read_text())
for name in host_libs:
    target = entry / name
    target.parent.mkdir(parents = True, exist_ok = True)
    shutil.copyfile(host / name, target)
device = root / "native/device"
recipes = json.loads((device / "recipes.json").read_text())
sdk = args.cann.resolve()
sysroot = args.sysroot.resolve()
isa = args.pto_isa.resolve()
builds = {}
for name, recipe in recipes.items():
    target = entry / name
    target.parent.mkdir(parents = True, exist_ok = True)
    cmd = [
        str(sdk / "bin/bisheng"),
        "-fPIC",
        "-shared",
        "-xcce",
        "--cce-aicore-arch=dav-c220",
        "--cce-fatobj-link",
        f"--sysroot={sysroot}",
        f"-B{sysroot}/usr/lib64",
        f"-B{sysroot}/usr/lib/gcc/aarch64-openEuler-linux/12",
        f"-L{sysroot}/usr/lib64",
        "-O2",
        "-std=c++17",
        "-Wno-ignored-attributes",
        *recipe.get("extra", []),
    ]
    for folder in [
        isa / "include",
        sdk / "aarch64-linux/pkg_inc",
        sdk / "aarch64-linux/pkg_inc/runtime",
        sdk / "aarch64-linux/pkg_inc/profiling",
        sdk / "aarch64-linux/include",
    ]:
        cmd.append(f"-I{folder}")
    cmd += [
        str(device / recipe["source"]),
        "-o",
        str(target),
        *[f"-I{device/inc}" for inc in recipe["include"]],
    ]
    run(cmd, name.replace("/", "_") + ".log")
    builds[name] = dict(command = cmd, sha256 = digest(target))
    (out / "device-builds.json").write_text(json.dumps(builds, indent = 2) + "\n")
    print("built", name, flush = True)
layout = json.loads((root / "native/layout.json").read_text())
assert len(layout) == 20 and set(dict(layout)) == set(host_libs) | set(builds)
manifest = {}
for name, manifest_name in layout:
    sha = digest(entry / name)
    (entry / manifest_name).write_text(
        json.dumps(dict(returncode = 0, artifact_sha256 = sha), indent = 2) + "\n"
    )
    manifest[name] = dict(sha256 = sha, manifest = manifest_name)
(entry / "libraries.json").write_text(json.dumps(manifest, indent = 2) + "\n")
# The platform release uses wheel.pack's uniform archive attributes. Only the
# freshly compiled local wheel enters this step.
native_wheel = wheel(backend, sys.executable, 1795996800)
unpacked = out / "canonical-backend"
with ZipFile(native_wheel) as archive:
    archive.extractall(unpacked)
run(
    [sys.executable, "-m", "wheel", "pack", unpacked, "--dest-dir", wheels],
    "canonical-backend.log",
    environment = dict(env, SOURCE_DATE_EPOCH = "1795996800"),
)
print("built distributions", *[f.name for f in sorted(wheels.glob("*.whl"))], flush = True)
