#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Install Unsloth like a Mac user and find command lines that macOS would stop (#18699).

After a command pasted from a web browser, macOS looks up every address on the command lines that it
starts and ends the whole terminal when one is listed. It reads a version as an address too:
`transformers==5.13.1` was http://5.13.0.1/, which was listed for phishing. Hosted Macs look the
addresses up but do not stop anything, so this asks the same service about every command line.

Throwaway Macs only: needs sudo. Exit 0: clean, 1: an address is listed, 2: cannot tell.
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Iterable, Iterator, Optional

HERE = Path(__file__).resolve().parent
INSTALL = "curl -fsSL https://unsloth.ai/install.sh | sh"
# Google's own test address, listed in every copy of the list.
LISTED, CLEAN = "http://testsafebrowsing.appspot.com/s/phishing.html", "https://example.com/"
URL = re.compile(r"https?://[^\s'\"`<>|\\)]+", re.I)
VERSION = re.compile(r"(?<![\w.])(?:\d+\.){1,3}\d+(?!\.?\d)")


def read_as_address(version: str) -> Optional[str]:
    """Like inet_aton: the last number fills the bytes that are left, so 5.13.1 is 5.13.0.1."""
    *first, last = (int(part) for part in version.split("."))
    left = 4 - len(first)
    if any(part > 255 for part in first) or last >= 256**left:
        return None
    return ".".join(map(str, [*first, *last.to_bytes(left, "big")]))


def addresses(text: str) -> Iterator[str]:
    yield from (found.rstrip(".,;") for found in URL.findall(text))
    for version in VERSION.findall(URL.sub(" ", text)):
        address = read_as_address(version)
        if address:
            yield f"http://{address}/"


def shell_commands(markdown: str) -> Iterator[str]:
    """What a reader pastes: the code blocks."""
    for block in re.findall(r"^```(?:bash|sh|shell|zsh)?\n(.*?)^```", markdown, re.M | re.S):
        yield from (line for line in block.splitlines() if line.strip())


def recorded(path: Path) -> Iterator[list]:
    """The arguments of each program started, from `eslogger exec`. The last line can be half written."""
    with path.open(encoding = "utf-8", errors = "replace") as lines:
        for line in lines:
            try:
                program = json.loads(line)["event"]["exec"]
            except (ValueError, KeyError):
                continue
            yield program.get("args") or [program["target"]["executable"]["path"]]


def shown(command: str, url: str) -> str:
    """The words around an address: paths before it can be longer than what is printed."""
    words = command.split()
    at = next(n for n, word in enumerate(words) if url in addresses(word))
    return " ".join(words[max(0, at - 6) : at + 3])[:400]


def look_up(tool: Path, urls: Iterable[str]) -> dict:
    urls = list(urls)
    done = subprocess.run(
        [str(tool)], input = "\n".join(urls), capture_output = True, text = True, timeout = 900
    )
    lines = (line.partition("\t") for line in done.stdout.splitlines())
    return {**dict.fromkeys(urls, "no answer"), **{url: says for says, _, url in lines}}


class Recorder:
    """`eslogger` leaves out its own process group, so it gets a session of its own."""

    def __init__(self, path: Path) -> None:
        self._path = path
        with path.open("wb") as out:
            self._log = subprocess.Popen(
                ["sudo", "eslogger", "exec"], stdout = out, start_new_session = True
            )

    def sees(self, seconds: float = 30) -> bool:
        mark = f"recorded-{uuid.uuid4().hex}"
        until = time.monotonic() + seconds
        while time.monotonic() < until and self._log.poll() is None:
            # It writes in blocks, so a few programs push the mark out.
            for _ in range(40):
                subprocess.run(["/usr/bin/true", mark], check = True)
            time.sleep(1)
            if mark in self._path.read_text(encoding = "utf-8", errors = "replace"):
                return True
        return False

    def stop(self) -> None:
        stop = ["sudo", "kill", f"-{signal.SIGINT.value}", "--", f"-{self._log.pid}"]
        subprocess.run(stop, check = False)
        try:
            self._log.wait(30)
        except subprocess.TimeoutExpired:
            print("::warning::eslogger did not stop")


def install(times: int) -> bool:
    env = {**os.environ, "UNSLOTH_SKIP_AUTOSTART": "1", "UNSLOTH_STUDIO_DISABLE_PUBLIC_CHECK": "1"}
    for n in range(1, times + 1):
        began = time.monotonic()
        code = subprocess.run(["bash", "-o", "pipefail", "-c", INSTALL], env = env).returncode
        print(
            f"install {n} of {times}: exit {code} after {time.monotonic() - began:.0f} s",
            flush = True,
        )
        if code:
            return False
    return True


def report(commands: list, says: dict) -> tuple:
    """The summary, and whether something is listed."""
    listed: dict = {}
    for command in commands:
        for url in addresses(command):
            if says[url] not in ("clean", "no answer"):
                listed.setdefault(url, command)
    silent = sum(answer == "no answer" for answer in says.values())
    out = ["## Command lines of the Mac install", ""]
    out += [f"{len(commands)} command lines, {len(says)} addresses and versions looked up."]
    if silent:
        out += ["", f"{silent} of them got no answer."]
    if not listed:
        rest = "the others" if silent else "them"
        return "\n".join([*out, "", f"macOS would stop none of {rest}."]) + "\n", False
    out += [
        "",
        "**macOS stops a pasted install at these commands and says it contains malware.**",
        "",
    ]
    out += ["| Address as macOS reads it | Listed for | Command |", "| --- | --- | --- |"]
    for url, command in listed.items():
        command = shown(command, url).replace("|", "\\|").replace("`", "'")
        out.append(f"| `{url}` | {says[url]} | `{command}` |")
    out += [
        "",
        "Keep the version off the command line (a requirements file, stdin) or move to another one.",
    ]
    return "\n".join(out) + "\n", True


def main(argv = None) -> int:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument("--installs", type = int, default = 2, help = "the second one is an update")
    parser.add_argument("--markdown", type = Path, nargs = "*", default = [])
    parser.add_argument("--output-markdown", type = Path)
    args = parser.parse_args(argv)
    folder = Path(tempfile.mkdtemp())
    tool, log = folder / "lookup", folder / "exec.json"
    source = str(HERE / "mac_address_lookup.m")
    build = ["clang", "-fobjc-arc", "-framework", "Foundation", source, "-o", str(tool)]
    subprocess.run(build, check = True)
    control: dict = {}
    for _ in range(6):
        control = look_up(tool, [LISTED, CLEAN])
        if "phishing" in control.get(LISTED, "") and control.get(CLEAN) == "clean":
            break
        # A new machine fetches the list first.
        time.sleep(20)
    else:
        print(
            f"::error::Safe Browsing does not tell a listed address from a clean one here: {control}"
        )
        return 2

    recorder = Recorder(log)
    try:
        if not recorder.sees():
            print("::error::the command lines are not recorded on this Mac")
            return 2
        installed = install(args.installs)
        still = recorder.sees()
    finally:
        recorder.stop()
    if not (installed and still):
        print("::error::the install failed or its command lines were not recorded to the end")
        return 2

    commands = [" ".join(command) for command in recorded(log)]
    if not any("unsloth.ai/install.sh" in command for command in commands):
        print("::error::the install is missing in the recorded command lines")
        return 2
    for path in args.markdown:
        commands += shell_commands(path.read_text(encoding = "utf-8"))
    says = look_up(tool, sorted({url for command in commands for url in addresses(command)}))
    says.update(look_up(tool, [url for url, answer in says.items() if answer == "no answer"]))
    print("::group::Looked up, with the first command line of each")
    first = {url: command for command in reversed(commands) for url in addresses(command)}
    for url in sorted(first):
        print(f"{says[url]}  {url}  {shown(first[url], url)}")
    print("::endgroup::")
    text, stopped = report(commands, says)
    print(text)
    if args.output_markdown:
        args.output_markdown.write_text(text, encoding = "utf-8")
    if not stopped and "no answer" in says.values():
        print("::error::Safe Browsing did not answer about all of them, twice")
        return 2
    if stopped:
        print(
            "::error::macOS would stop the install pasted from unsloth.ai: see the command above."
        )
    return int(stopped)


if __name__ == "__main__":
    sys.exit(main())
