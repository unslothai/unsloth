"""Build the seven host DSOs without runtime references to the build machine."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sysconfig

parser = argparse.ArgumentParser()
parser.add_argument("--cxx", default = os.environ.get("CXX", "c++"))
parser.add_argument("--sysroot", type = Path)
parser.add_argument("--cann", type = Path, required = True)
parser.add_argument("--torch-dir", type = Path)
parser.add_argument("--torch-npu-dir", type = Path)
parser.add_argument("--python-include", type = Path)
parser.add_argument("--out", type = Path, required = True)
args = parser.parse_args()
here = Path(__file__).resolve().parent
out = args.out.resolve()
out.mkdir(exist_ok = False)


def package(name):
    spec = importlib.util.find_spec(name)
    if spec is None or spec.origin is None:
        raise RuntimeError(f"Build dependency {name} is missing")
    return Path(spec.origin).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


torch = args.torch_dir or package("torch")
npu = args.torch_npu_dir or package("torch_npu")
python_include = args.python_include or Path(sysconfig.get_path("include"))
entries = json.loads((here / "inputs.json").read_text())
extra_header = here / "sources/decode_state_buffers.h"
if sha(extra_header) != (here / "decode-header.sha256").read_text().strip():
    raise ValueError("private queue header differs from source identity")
results = {}
for rel, row in entries.items():
    source = here / row["source"]
    if sha(source) != row["sha256"]:
        raise ValueError(f"Source identity mismatch for {rel}")
    target = out / rel
    target.parent.mkdir(parents = True, exist_ok = True)
    command = [args.cxx]
    if args.sysroot:
        command += [f"--sysroot={args.sysroot.resolve()}"]
    flags = row["flags"]
    command += [f for f in flags if not f.startswith("-l")]
    includes = [
        torch / "include",
        torch / "include/torch/csrc/api/include",
        npu / "include",
        args.cann / "include",
    ]
    if row["use_python"]:
        includes.insert(0, python_include)
    command += [f"-I{folder}" for folder in includes]
    # Retain diagnostic source names, excluding user-specific source/SDK directories.
    for folder, label in [
        (here, "f01-host"),
        (torch, "torch"),
        (npu, "torch_npu"),
        (args.cann, "cann"),
        (python_include, "cpython-3.11/include"),
    ]:
        command += [f"-ffile-prefix-map={folder.resolve()}={label}"]
    command += [str(source), "-o", str(target)]
    command += [f"-L{x}" for x in (torch / "lib", npu / "lib", args.cann / "lib64")]
    command += [f for f in flags if f.startswith("-l")]
    log = target.with_suffix(".build.log")
    with log.open("x") as stream:
        done = subprocess.run(command, stdout = stream, stderr = subprocess.STDOUT)
    results[rel] = dict(command = command, returncode = done.returncode, source_sha256 = sha(source))
    if not done.returncode:
        dynamic = subprocess.check_output(["readelf", "-d", str(target)], text = True)
        if any(tag in dynamic for tag in ("(RPATH)", "(RUNPATH)")):
            raise ValueError(f"Linker emitted search metadata for {rel}")
        results[rel]["sha256"] = sha(target)
        results[rel]["needed"] = [
            line.split("[", 1)[-1].split("]")[0]
            for line in dynamic.splitlines()
            if "(NEEDED)" in line
        ]
    (out / "relink.json").write_text(json.dumps(results, indent = 2) + "\n")
    print(rel, done.returncode, flush = True)
    if done.returncode:
        raise SystemExit(done.returncode)
