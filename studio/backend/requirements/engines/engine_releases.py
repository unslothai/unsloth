# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Finds the vLLM / SGLang releases built on each PyTorch minor and drafts the lock for a new one.

    python engine_releases.py status                  # newest stable release per torch minor
    python engine_releases.py lock sglang 2.15.0 --cuda cu132
    python engine_releases.py lock vllm 2.15.0 --cuda cu132 --version 0.37.0

`lock` copies the engine's newest `.in` / `.excludes`, moves the engine, torch, torchvision,
torchaudio and transformers pins to the release's own, writes `.overrides` when the release pins
another torch patch than the one asked for (vLLM 0.35.0 pins 2.14.0, Studio and SGLang use 2.14.1)
or the copied lock overrides another package,
runs `uv pip compile` and engine_compat.py, and prints the PROFILES row to add to
core/inference/engine_install.py. Only stable releases are considered. Imports nothing of Studio's."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import InvalidVersion, Version

HERE = Path(__file__).resolve().parent
ENGINES = ("vllm", "sglang")
_PIN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9_.\-]*)==(\S+)")


def pypi(name: str, version: str | None = None) -> dict:
    url = (
        f"https://pypi.org/pypi/{name}/{version}/json"
        if version
        else f"https://pypi.org/pypi/{name}/json"
    )
    with urllib.request.urlopen(url, timeout = 60) as r:
        return json.load(r)


def exact_pins(requires_dist: list[str] | None) -> dict[str, str]:
    """{name: version} for unconditional `name==version` requirements (extras and markers skipped)."""
    pins = {}
    for raw in requires_dist or []:
        req = Requirement(raw)
        if req.marker is not None and not req.marker.evaluate(
            {"extra": "", "sys_platform": "linux", "platform_machine": "x86_64"}
        ):
            continue
        specs = list(req.specifier)
        if len(specs) == 1 and specs[0].operator == "==":
            pins[req.name.lower()] = specs[0].version
    return pins


def torch_minor(version: str) -> str:
    return ".".join(version.split("+")[0].split(".")[:2])


def stable(version: str) -> bool:
    try:
        parsed = Version(version)
    except InvalidVersion:
        return False
    return not (parsed.is_prerelease or parsed.is_devrelease)


def newest_per_torch_minor(releases: dict[str, dict[str, str]]) -> dict[str, tuple[str, str]]:
    """{torch minor: (newest stable release, its torch pin)} from {release: exact pins}."""
    best: dict[str, tuple[str, str]] = {}
    for version, pins in releases.items():
        torch = pins.get("torch")
        if not torch or not stable(version):
            continue
        minor = torch_minor(torch)
        if minor not in best or Version(version) > Version(best[minor][0]):
            best[minor] = (version, torch)
    return best


def release_pins(engine: str, since: str = "0.5.0") -> dict[str, dict[str, str]]:
    """Exact pins of each stable release from `since` on (one PyPI request per release)."""
    versions = [
        v
        for v, files in pypi(engine)["releases"].items()
        if files and stable(v) and Version(v) >= Version(since)
    ]
    return {v: exact_pins(pypi(engine, v)["info"].get("requires_dist")) for v in versions}


def locked_releases() -> dict[str, dict[str, list[tuple[str, str, str]]]]:
    """{engine: {torch minor: [(release, torch pin, lock stem)]}} from the committed CUDA `.in` files."""
    locked: dict[str, dict[str, list[tuple[str, str, str]]]] = {}
    for path in sorted(HERE.glob("*-linux-cu*.in")):
        pins = dict(
            m.groups() for m in map(_PIN.match, path.read_text(encoding = "utf-8").splitlines()) if m
        )
        for engine in ENGINES:
            if path.name.startswith(engine + "-") and pins.get(engine) and pins.get("torch"):
                locked.setdefault(engine, {}).setdefault(torch_minor(pins["torch"]), []).append(
                    (pins[engine], pins["torch"], path.stem)
                )
    return locked


def status() -> None:
    locked = locked_releases()
    for engine in ENGINES:
        print(f"== {engine}")
        for minor, (version, torch) in sorted(
            newest_per_torch_minor(release_pins(engine)).items(), key = lambda kv: Version(kv[0])
        ):
            have = ", ".join(
                f"{v} in {stem} (torch {t})" for v, t, stem in locked.get(engine, {}).get(minor, [])
            )
            print(
                f"  torch {minor}: {engine} {version} pins torch=={torch}"
                + (f"  locked: {have}" if have else "")
            )


def newest_template(engine: str) -> Path:
    """The engine's CUDA `.in` on the newest torch (by its pin: `torch29` sorts after `torch214`)."""
    newest = max(
        ((Version(t), stem) for v, t, stem in sum(locked_releases().get(engine, {}).values(), [])),
        default = None,
    )
    if newest is None:
        sys.exit(f"No committed {engine} CUDA lock to start from.")
    return HERE / f"{newest[1]}.in"


def draft_in(template: str, engine: str, version: str, torch: str, pins: dict[str, str]) -> str:
    lines = []
    for line in template.splitlines():
        match = _PIN.match(line)
        name = match.group(1).lower() if match else None
        if name == engine:
            line = f"{engine}=={version}"
        elif name == "torch":
            line = f"torch=={torch}"
        elif name in ("torchvision", "torchaudio", "transformers") and name in pins:
            line = f"{name}=={pins[name]}"
        lines.append(line)
    return "\n".join(lines) + "\n"


def excluded(path: Path) -> tuple[str, ...]:
    """The package names of an `.excludes` file, in order, comments and blank lines skipped."""
    lines = (
        line.split("#", 1)[0].strip() for line in path.read_text(encoding = "utf-8").splitlines()
    )
    return tuple(line for line in lines if line)


def carried_overrides(template: Path) -> list[str]:
    """The template's overrides of other packages than torch, which is overridden per release."""
    path = template.with_suffix(".overrides")
    lines = path.read_text(encoding = "utf-8").splitlines() if path.is_file() else []
    return [
        line
        for line in lines
        if line and not line.startswith("#") and Requirement(line).name != "torch"
    ]


def lock(engine: str, torch: str, cuda: str, version: str | None, dry_run: bool) -> None:
    candidates = {
        v: p
        for v, p in release_pins(engine).items()
        if p.get("torch") and torch_minor(p["torch"]) == torch_minor(torch)
    }
    if version:
        candidates = {v: p for v, p in candidates.items() if v == version}
    if not candidates:
        sys.exit(f"No stable {engine} release pins torch {torch_minor(torch)}.x yet.")
    version = max(candidates, key = Version)
    pins = candidates[version]
    stem = f"{engine}-linux-{cuda}-torch{torch_minor(torch).replace('.', '')}"
    template = newest_template(engine)
    text = draft_in(template.read_text(encoding = "utf-8"), engine, version, torch, pins)
    overrides = (
        None
        if pins["torch"] == torch
        else f"# {engine} {version} pins torch=={pins['torch']}; the lock shares Studio's torch {torch}.\ntorch=={torch}\n"
    )
    carried = carried_overrides(template)
    if carried:
        overrides = "\n".join(
            [
                (overrides or "")
                + f"# From {template.stem}: drop what {engine} {version} accepts.",
                *carried,
                "",
            ]
        )
    print(f"{stem}: {engine} {version} (pins torch=={pins['torch']}) from template {template.name}")
    if cuda != "cu130":
        print(
            "  check the nvidia-cuda-nvcc / nvvm / cccl / crt pins: they must be the CUDA release torch "
            + torch
            + " uses"
        )
    if dry_run:
        print(text + (overrides or ""))
        return
    (HERE / f"{stem}.in").write_text(text, encoding = "utf-8")
    (HERE / f"{stem}.excludes").write_text(
        template.with_suffix(".excludes").read_text(encoding = "utf-8"), encoding = "utf-8"
    )
    command = [
        "uv",
        "pip",
        "compile",
        f"{stem}.in",
        "--python-version",
        "3.13",
        "--python-platform",
        "x86_64-manylinux_2_34",
        "--index-url",
        "https://pypi.org/simple",
        "--refresh",
        "--generate-hashes",
        "--excludes",
        f"{stem}.excludes",
        "--constraints",
        "security-floors.constraints",
    ]
    if overrides:
        (HERE / f"{stem}.overrides").write_text(overrides, encoding = "utf-8")
        command += ["--overrides", f"{stem}.overrides"]
    subprocess.run([*command, "-o", f"{stem}.txt"], cwd = HERE, check = True)
    subprocess.run([sys.executable, str(HERE / "engine_compat.py"), stem], cwd = HERE, check = True)
    row = {"version": version, "torch": torch, "lock": stem}
    if cuda != "cu130":
        row["cuda"] = cuda
    # The install check must skip exactly what the compile excluded, else it reports them missing.
    row["omit"] = excluded(HERE / f"{stem}.excludes")
    if overrides:
        row["overrides"] = tuple(
            Requirement(line).name
            for line in overrides.splitlines()
            if line and not line.startswith("#")
        )
    print(
        "Add to PROFILES[%r]['releases'] (newest first), then GPU-check install, launch and a generation:"
        % engine
    )
    print("  " + repr(row))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest = "command", required = True)
    sub.add_parser("status")
    draft = sub.add_parser("lock")
    draft.add_argument("engine", choices = ENGINES)
    draft.add_argument("torch", help = "the Studio torch to share, e.g. 2.15.0")
    draft.add_argument(
        "--cuda", default = "cu130", help = "PyTorch CUDA flavour (torch 2.15 ships cu132 only)"
    )
    draft.add_argument("--version", help = "a specific release instead of the newest")
    draft.add_argument("--dry-run", action = "store_true")
    args = parser.parse_args()
    if args.command == "status":
        status()
    else:
        lock(args.engine, args.torch, args.cuda, args.version, args.dry_run)
