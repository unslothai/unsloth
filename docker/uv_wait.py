#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Run a build command so that uv and pip only take packages public for 3 days.

    uv_wait.py [PINS ...] -- uv pip install ...

Used while an image is built, never inside a finished one. Our own packages never wait.
Nor does a release that our own pins name (`transformers>=5.30.0`, hours old): that version
is let through, and what it names in turn, but nothing uploaded after it. The pins are read
from the command, from PINS (files, or an unslothai git URL) and from requirement files.
A failed install never lifts the wait: whoever can make one fail could use that.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

WAIT_DAYS = 3
# A release's wheels arrive over minutes to hours.
UPLOAD_SPAN = timedelta(hours = 6)
OURS = ("unsloth", "unsloth-zoo")
# This index gives no upload times, and uv drops a file without one: exempt the index itself, so
# that the same names on PyPI still wait.
AMD_INDEX = "https://repo.amd.com/rocm/whl/"

PIN = re.compile(
    r"""(?:^|[\s"'(])([A-Za-z0-9][\w.-]*)(?:\[[^\]]*\])? ?\(?((?:[<>=!~]=?=?[\w.*+!-]+,? ?)+)""",
    re.M,
)
NAMED = re.compile(r"(?:[>~]=|===?)([0-9][\w.!]*)")
OUR_GIT = re.compile(r"github\.com/(unslothai/[\w.-]+?)(?:\.git)?@([\w./-]+)")


def fetch(url):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout = 30) as response:
                return response.read().decode()
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return ""
            problem = error
        except OSError as error:
            problem = error
    print(f">> uv_wait: {url}: {problem}; nothing it names skips the wait", file = sys.stderr)
    return ""


def pins(text):
    text = re.sub(r"^\s*#.*", "", text, flags = re.M)
    return {
        (re.sub(r"[-_.]+", "-", name).lower(), version)
        for name, spec in PIN.findall(text)
        for version in NAMED.findall(spec)
    }


def read_pins(files, command):
    texts = list(command) + [f for f in files if not os.path.exists(f)]
    files = [f for f in files if os.path.exists(f)]
    files += [a for a in command if a.endswith((".txt", ".in", ".lock")) and os.path.exists(a)]
    for path in files:
        with open(path, encoding = "utf-8") as handle:
            texts.append(handle.read())
    for repo, ref in set(OUR_GIT.findall("\n".join(texts))):
        texts.append(fetch(f"https://raw.githubusercontent.com/{repo}/{ref}/pyproject.toml"))
    return pins("\n".join(texts))


def release(pin):
    """(first upload, requirements) of an exact version on PyPI, or None."""
    page = fetch("https://pypi.org/pypi/{}/{}/json".format(*pin))
    data = json.loads(page) if page else {}
    if not data.get("urls"):
        return None
    first = min(f["upload_time_iso_8601"] for f in data["urls"])
    return datetime.fromisoformat(first.replace("Z", "+00:00")), data["info"]["requires_dist"] or []


def young_releases(todo, now):
    """{name: cutoff} for each named version younger than the wait."""
    cutoffs, seen = {}, set()
    with ThreadPoolExecutor(16) as pool:
        while todo:
            seen |= todo
            batch, todo = sorted(p for p in todo if p[0] not in OURS), set()
            for (name, version), found in zip(batch, pool.map(release, batch)):
                if not found or found[0] <= now - timedelta(days = WAIT_DAYS):
                    continue
                cutoffs[name] = max(found[0] + UPLOAD_SPAN, cutoffs.get(name, found[0]))
                todo |= pins("\n".join(found[1])) - seen
                print(
                    f">> WAIT LIFTED: {name} {version} is younger than {WAIT_DAYS} days, but our pins "
                    f"lead to it. Taking {name} up to {cutoffs[name]:%Y-%m-%d %H:%M} UTC.",
                    file = sys.stderr,
                )
    return cutoffs


def uv_config(command, cutoffs):
    """(uv.toml, command): an extra index of AMD moves from the command into the file."""
    packages = {name: "false" for name in OURS}
    packages.update((name, f'"{cutoff.isoformat()}"') for name, cutoff in cutoffs.items())
    table = ", ".join(f'"{name}" = {value}' for name, value in packages.items())
    text = f'exclude-newer = "P{WAIT_DAYS}D"\nexclude-newer-package = {{ {table} }}\n'
    command = list(command)
    for at in range(len(command) - 1, 0, -1):
        if command[at].startswith(AMD_INDEX) and command[at - 1] == "--extra-index-url":
            text += f'[[index]]\nurl = "{command[at]}"\nexclude-newer = false\n'
            del command[at - 1 : at + 1]
    return text, command


def main(argv):
    split = argv.index("--")
    files, command = argv[:split], argv[split + 1 :]
    cutoffs = young_releases(read_pins(files, command), datetime.now(timezone.utc))
    print(f">> uv_wait: only packages public for {WAIT_DAYS} days", file = sys.stderr)
    text, command = uv_config(command, cutoffs)
    with tempfile.TemporaryDirectory() as folder:
        config = os.path.join(folder, "uv.toml")
        with open(config, "w", encoding = "utf-8") as handle:
            handle.write(text)
        env = {**os.environ, "UV_CONFIG_FILE": config, "PIP_UPLOADED_PRIOR_TO": f"P{WAIT_DAYS}D"}
        return subprocess.run(command, env = env).returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
