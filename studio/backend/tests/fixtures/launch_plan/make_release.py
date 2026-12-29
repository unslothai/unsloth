# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Refresh release.json from the latest llama.cpp release, or TAG (1.3 GB download, Linux x86-64 only). Then renew golden.txt: _launch_plan_harness.py --regen."""

from __future__ import annotations

import argparse
import ast
import glob
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
OUT = os.path.join(HERE, "release.json")
REPO = "unslothai/llama.cpp"
SYSTEMS = {
    "cuda-linux": "linux-x64-cuda13-older.tar.gz",
    "cuda-win": "windows-x64-cuda13-older.zip",
    "rocm-linux": "linux-x64-rocm-gfx110X.tar.gz",
    "rocm-win": "windows-x64-rocm-gfx110X.zip",
    "vulkan-linux": "linux-x64-vulkan.tar.gz",
    "vulkan-win": "windows-x64-vulkan.zip",
}
KINDS = {
    "cuda-linux": "linux-cuda",
    "cuda-win": "windows-cuda",
    "rocm-linux": "linux-rocm",
    "rocm-win": "windows-rocm",
    "vulkan-linux": "linux-vulkan",
    "vulkan-win": "windows-vulkan",
}
_LIBRARY = re.compile(
    r"(lib(llama|llama-common|llama-server-impl|mtmd|ggml|ggml-base|ggml-cuda|ggml-hip|ggml-vulkan|ggml-cpu-haswell)\.so[.\d]*"
    r"|(llama|llama-common|llama-server-impl|mtmd|ggml|ggml-base|ggml-cuda|ggml-hip|ggml-vulkan|ggml-cpu-haswell)\.dll)$"
)
_STRING = re.compile(rb"[\x20-\x7e]{5,300}(?=\0)")
_VARIABLE = re.compile(rb"[A-Z][A-Z0-9]*(_[A-Z0-9]+)+")
# Found as Studio finds it: a printable byte of the data before a name does not hide it.
_NAME = re.compile(rb"(?:GGML|LLAMA)(?:_[A-Z0-9]+)+(?=\0)")
_WIDE = re.compile(rb"(?:[A-Z0-9_]\0){8,}\0\0")  # a variable a DLL reads with _wgetenv
_NEEDED = re.compile(rb"lib[\w-]+\.so[.\d]*|[\w-]+\.dll")
_STAMP = b"Cuda compilation tools"
_MARKER_NAME = re.compile(r"_MARKERS?$")


def fetch(url):
    headers = {"User-Agent": "launch-plan-fixtures"}
    if os.environ.get("GH_TOKEN") and url.startswith("https://api.github.com/"):
        headers["Authorization"] = "Bearer " + os.environ["GH_TOKEN"]
    with urllib.request.urlopen(urllib.request.Request(url, headers = headers), timeout = 600) as r:
        return r.read()


def published(tag = None):
    where = f"tags/{tag}" if tag else "latest"
    return json.loads(fetch(f"https://api.github.com/repos/{REPO}/releases/{where}"))


def markers():
    found = set()
    for path in glob.glob(os.path.join(BACKEND, "**", "*.py"), recursive = True):
        if os.sep + "tests" + os.sep in path:
            continue
        with open(path, encoding = "utf-8") as f:
            source = f.read()
        roots = [ast.parse(source)]
        if "binary_scan" not in source:
            # llama_server_preempt.py and lookup_tables.py only define markers that llama_cpp.py scans for.
            roots = [
                n.value
                for n in roots[0].body
                if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and _MARKER_NAME.search(t.id) for t in n.targets)
            ]
        for node in (n for root in roots for n in ast.walk(root)):
            if isinstance(node, ast.Constant) and isinstance(node.value, bytes):
                value = node.value.strip(b"\0")
                if len(value) >= 5 and not _VARIABLE.fullmatch(value) and value.isascii():
                    found.add(value.decode("ascii"))
    return sorted(found)


def _patterns(texts):
    yield re.compile(b"|".join(re.escape(t.encode()) for t in texts))
    for text in texts:
        if re.escape(text) != text:
            try:
                yield re.compile(text.encode())
            except re.error:
                pass


def names_in(data, wanted):
    kept = {
        s
        for s in set(_STRING.findall(data))
        if (len(s) >= 8 and _VARIABLE.fullmatch(s)) or _NEEDED.fullmatch(s) or _STAMP in s
    }
    kept.update(s for s in _NAME.findall(data) if len(s) >= 8)
    for pattern in wanted:
        seen = set()
        for m in pattern.finditer(data):
            if m.group() in seen or len(seen) > 40:
                continue
            seen.add(m.group())
            lo, hi = m.span()
            while lo and 32 <= data[lo - 1] < 127:
                lo -= 1
            while hi < len(data) and 32 <= data[hi] < 127:
                hi += 1
            if 5 <= hi - lo <= 300:
                kept.add(data[lo:hi].strip(b"\0"))
    wide = {m[:-2:2] for m in _WIDE.findall(data)}
    return {s.decode("ascii", "replace") for s in kept} | {
        "utf-16 " + s.decode() for s in wide if _VARIABLE.fullmatch(s)
    }


def members(name, blob):
    if name.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            for info in z.infolist():
                yield os.path.basename(info.filename), None, lambda i = info: z.read(i)
        return
    with tarfile.open(fileobj = io.BytesIO(blob)) as t:
        for m in t.getmembers():
            if m.isreg():
                yield os.path.basename(m.name), None, lambda m = m: t.extractfile(m).read()
            elif m.issym():
                yield os.path.basename(m.name), os.path.basename(m.linkname), None


def server_help(blob):
    with tempfile.TemporaryDirectory() as d:
        with tarfile.open(fileobj = io.BytesIO(blob)) as t:
            t.extractall(d, filter = "data")
        server = glob.glob(os.path.join(d, "**", "llama-server"), recursive = True)[0]
        env = {"LD_LIBRARY_PATH": os.path.dirname(server), "PATH": "/usr/bin:/bin", "HOME": d}
        run = lambda *a: subprocess.run([server, *a], env = env, capture_output = True, text = True)  # noqa: E731
        version = run("--version")
        line = re.search(r"^version: (.*)$", version.stdout + version.stderr, re.M)
        return run("--help").stdout, line.group(1)


def build(tag = None):
    release = published(tag)
    assets = {a["name"]: a["browser_download_url"] for a in release["assets"]}
    manifest = json.loads(fetch(assets["llama-prebuilt-manifest.json"]))
    wanted = list(_patterns(markers()))
    where, systems, out = {}, {}, {"tag": release["tag_name"], "commit": manifest["source_commit"]}
    for system, tail in SYSTEMS.items():
        name = next(n for n in assets if n.endswith(tail) and n.startswith("app-"))
        print("reading", name, flush = True)
        blob = fetch(assets[name])
        libs = {}
        for file, link, read in members(name, blob):
            if _LIBRARY.match(file) or file in ("llama-server", "llama-server.exe"):
                libs[file] = link
                for s in names_in(read(), wanted) if read else ():
                    where.setdefault(s, set()).add(f"{system}/{file}")
        systems[system] = {
            "files": dict(sorted(libs.items())),
            "packages": [
                {
                    k: a[k]
                    for k in (
                        "bundle_profile",
                        "coverage_class",
                        "supported_sms",
                        "gfx_target",
                        "mapped_targets",
                    )
                    if a.get(k)
                }
                for a in manifest["artifacts"]
                if a["install_kind"] == KINDS[system]
                and "-arm64-" not in a["asset_name"]
                and not str(a.get("bundle_profile", "")).startswith("cuda12")
            ],
        }
        if system == "cuda-linux":
            help_text, out["build"] = server_help(blob)
    groups = {}
    for s, files in where.items():
        groups.setdefault(tuple(sorted(files)), []).append(s)
    out.update(
        systems = systems,
        strings = [{"in": list(k), "has": sorted(v)} for k, v in sorted(groups.items())],
        help = help_text.splitlines(),
    )
    return out


def main():
    ap = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawTextHelpFormatter)
    ap.add_argument("tag", nargs = "?")
    out = build(ap.parse_args().tag)
    with open(OUT, "w", encoding = "utf-8", newline = "\n") as f:
        json.dump(out, f, indent = 0, ensure_ascii = False)
        f.write("\n")
    print(OUT, out["tag"], os.path.getsize(OUT) >> 10, "KB")


if __name__ == "__main__":
    sys.exit(main())
