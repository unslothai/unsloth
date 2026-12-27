# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


from __future__ import annotations

import json
import re
import shlex
import sys
from pathlib import PurePosixPath, PureWindowsPath
from typing import Mapping, NamedTuple, Optional
from urllib.parse import quote, urlsplit

from core.inference.mcp_client import join_stdio_command, parse_stdio_command
from core.inference.mcp_config_import import ParsedMcpEntry, parse_mcp_config

_COMMENT = re.compile(r'("(?:\\.|[^"\\])*")|//[^\n]*|/\*.*?\*/', re.S)
_TRAILING_COMMA = re.compile(r'("(?:\\.|[^"\\])*")|,(?=\s*[}\]])', re.S)
_ASSIGNMENT = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=(.*)", re.S)
_NOT_A_NAME = frozenset({"mcp", "server", "servers", "mcp-server", "latest", "sse", "api", "www"})
_UNREADABLE = (
    "Unsloth could not read this. Paste a link, a command, or the JSON from the app's guide."
)


def _strip(pattern: re.Pattern, text: str) -> str:
    return pattern.sub(lambda match: match[1] or "", text)


def _load_json(text: str) -> Optional[dict]:
    text = _strip(_TRAILING_COMMA, _strip(_COMMENT, text)).strip().rstrip(",")
    for candidate in (text, f"{{{text}}}"):
        try:
            value = json.loads(candidate)
        except (ValueError, RecursionError):
            continue
        if isinstance(value, dict):
            return value
    return None


def _load_toml(text: str) -> Optional[dict]:
    if sys.version_info >= (3, 11):
        import tomllib  # novermin
    else:
        import tomli as tomllib
    from core.inference.mcp_local_configs import _codex_servers

    try:
        config = tomllib.loads(text)
    except (ValueError, RecursionError):
        return None
    return _codex_servers(config, []) if isinstance(config.get("mcp_servers"), dict) else None


def _name_from_url(url: str) -> str:
    host = urlsplit(url).hostname or "App"
    if ":" in host or re.fullmatch(r"[\d.]+", host):
        return host
    labels = [label for label in host.split(".") if label not in _NOT_A_NAME]
    if len(labels) > 1:
        labels = labels[:-1]
    return labels[-1].replace("-", " ").capitalize() if labels else host


def _name_from_command(argv: list[str]) -> str:
    program = PureWindowsPath(argv[0]).name.lower()
    runs_other = re.fullmatch(
        r"(npx|bunx|uvx|uv|npm|pnpm|yarn|bun|deno|docker|node|python[\d.]*)(\.exe|\.cmd)?", program
    )
    skip = {"-y", "--yes", "run", "dlx", "exec", "x", "tool", "-m", "--from", "-i", "--rm"}
    candidates = [a for a in argv[1:] if a not in skip and not a.startswith("-") and "=" not in a]
    subject = candidates[0] if runs_other and candidates else argv[0]
    subject = re.sub(r"(?<=.)@[^/@]*$", "", subject.replace("\\", "/"))
    scope, _, package = subject.partition("/")
    if scope.startswith("@") and package in ("mcp", "mcp-server", "server"):
        return scope[1:]
    name = PurePosixPath(subject.split(":")[0]).name
    name = re.sub(r"\.(py|js|mjs|ts|exe|cmd|sh)$", "", name)
    name = re.sub(r"^(mcp-server-|server-|mcp-)|(-mcp-server|-mcp|-server)$", "", name)
    return name or program


def _split_command(text: str) -> list[str]:
    joined = re.sub(r"\\\r?\n\s*", " ", text).strip()
    joined = re.sub(r"^[$>]\s+", "", joined)
    try:
        return shlex.split(joined) if sys.platform != "win32" else parse_stdio_command(joined)
    except ValueError:
        return []


def _from_cli(argv: list[str]) -> Optional[tuple[Optional[str], list[str], dict, dict]]:
    if argv[1:3] != ["mcp", "add"]:
        return None
    env: dict[str, str] = {}
    headers: dict[str, str] = {}
    positional: list[str] = []
    rest = argv[3:]
    while rest:
        arg = rest.pop(0)
        if arg == "--":
            positional += rest
            break
        flag, _, inline = arg.partition("=")
        if flag in ("-e", "--env", "-H", "--header", "-s", "--scope", "-t", "--transport", "--url"):
            value = inline or (rest.pop(0) if rest else "")
            if flag in ("-e", "--env") and (match := _ASSIGNMENT.fullmatch(value)):
                env[match[1]] = match[2]
            elif flag in ("-H", "--header") and ":" in value:
                key, _, content = value.partition(":")
                headers[key.strip()] = content.strip()
            elif flag == "--url":
                positional.append(value)
        elif len(positional) >= 2 or not arg.startswith("-"):
            positional.append(arg)
    return (positional[0] if positional else None), positional[1:], env, headers


_RUNNERS = {
    "npx": (1, "npm"),
    "bunx": (1, "npm"),
    "npm exec": (2, "npm"),
    "npm x": (2, "npm"),
    "pnpm dlx": (2, "npm"),
    "yarn dlx": (2, "npm"),
    "bun x": (2, "npm"),
    "uvx": (1, "PyPI"),
    "uv tool run": (3, "PyPI"),
    "pipx run": (2, "PyPI"),
    "docker run": (2, "Docker"),
    "podman run": (2, "Docker"),
}
_NAMES_PACKAGE = {"npm": {"--package", "-p"}, "PyPI": {"--from", "--spec"}, "Docker": set()}
_TAKES_VALUE = {
    "npm": set("--registry --cache -c --call -w --workspace".split()),
    "PyPI": set(
        "-w --with --with-editable --with-requirements -p --python --index --default-index -i "
        "--index-url --extra-index-url -f --find-links --env-file --cache-dir --config-file "
        "--directory --project --prerelease --resolution --exclude-newer --pip-args".split()
    ),
    "Docker": set(
        "-e --env --env-file -v --volume --mount --name --network --net -p --publish -u --user "
        "-w --workdir --entrypoint --platform --pull -l --label --memory -m --cpus --add-host "
        "--gpus --device --cap-add --cap-drop --security-opt --shm-size --tmpfs -h --hostname "
        "--restart --runtime --dns --ulimit --log-driver".split()
    ),
}
_ALONE = {
    "npm": set(
        "-y --yes --no-install -q --quiet --silent --prefer-offline --offline --bun".split()
    ),
    "PyPI": set("-q --quiet -v --verbose --isolated --no-cache --refresh --offline -U".split()),
    "Docker": set(
        "-i --interactive -t --tty -it -ti --rm -d --detach --init --read-only --privileged".split()
    ),
}


def package(url: str) -> tuple[Optional[str], Optional[str]]:
    """The full name of what a command downloads, so a lookalike shows."""
    try:
        argv = parse_stdio_command(url)
    except ValueError:
        return None, None
    words = [re.sub(r"\.(exe|cmd)$", "", PureWindowsPath(argv[0]).name.lower())] + argv[1:]
    length, registry = next(
        (_RUNNERS[key] for n in (3, 2, 1) if (key := " ".join(words[:n])) in _RUNNERS), (0, None)
    )
    if registry is None:
        return None, None
    rest = iter(words[length:])
    for word in rest:
        flag, joined, value = word.partition("=")
        if flag in _NAMES_PACKAGE[registry]:
            word = value if joined else next(rest, "")
        elif word.startswith("-"):
            if not joined and flag in _TAKES_VALUE[registry]:
                next(rest, None)
            elif not joined and word not in _ALONE[registry]:
                break  # Its value could pass for the package: no name is better than a wrong one.
            continue
        return re.sub(r"//[^/@]*@", "//", word) or None, registry
    return None, registry


def program(url: str, local: bool) -> str:
    if not local:
        return urlsplit(url).hostname or url
    try:
        argv = parse_stdio_command(url)
    except (ValueError, IndexError):
        return ""
    name = package(url)[0] or _name_from_command(argv)
    return " ".join(dict.fromkeys((PureWindowsPath(argv[0]).name, name)))


_PACKAGE_PAGES = (
    (r"(?:www\.)?npmjs\.com/package/((?:@[\w.-]+/)?[\w.-]+)", "npx -y {}"),
    (r"pypi\.org/(?:project|p)/([\w.-]+)", "uvx {}"),
)


def _package_page(text: str) -> str:
    for page, command in _PACKAGE_PAGES:
        if match := re.fullmatch(rf"https?://{page}(?:/v/[\w.-]+)?/?(?:[?#]\S*)?", text, re.I):
            return command.format(match[1])
    return text


def _parse_line(text: str) -> Optional[ParsedMcpEntry]:
    text = _package_page(text)
    if re.fullmatch(r"https?://\S+", text, re.I):
        return ParsedMcpEntry(_name_from_url(text), text, None, False)
    argv = _split_command(text)
    name, env, headers = None, {}, {}
    while argv and (match := _ASSIGNMENT.fullmatch(argv[0])):
        env[match[1]] = match[2]
        argv = argv[1:]
    if argv and (cli := _from_cli(argv)) is not None:
        name, argv, more, headers = cli
        env.update(more)
    if not argv or any(character in argv[0] for character in "{}[]<>\"'"):
        return None
    if re.match(r"https?://", argv[0], re.I):
        return ParsedMcpEntry(name or _name_from_url(argv[0]), argv[0], headers or None, False)
    return ParsedMcpEntry(
        name or _name_from_command(argv), join_stdio_command(argv), env or None, True
    )


_PLACEHOLDER = re.compile(
    r"<[^<>]+>|\$?\{[^{}]*\}|(?i:\b(your|insert|replace|enter)\b.*)|x{4,}|\*{3,}|\.{3}|(?i:YOUR_\w+|\w+_HERE)"
)


def _ask_for_placeholders(entry: ParsedMcpEntry) -> ParsedMcpEntry:
    from core.inference.mcp_local_configs import is_credential_header

    missing = list(entry.missing or [])
    headers = dict(entry.headers or {})
    for key, value in headers.items():
        blank = not value.strip() and is_credential_header(key)
        if key not in missing and (blank or _PLACEHOLDER.search(value)):
            missing.append(key)
            headers[key] = "Bearer " if value.lower().startswith("bearer ") else ""
    entry.headers, entry.missing = headers or None, missing or None
    secret = entry.client_secret
    if not isinstance(secret, str) or "${" in secret or _PLACEHOLDER.search(secret):
        entry.client_secret = None
    return entry


_REFERENCE = re.compile(r"\$\{(?:env:)?([A-Z][A-Z0-9_]*)\}")


# "KEY": "${KEY}" sets nothing: it stands for the reader's own value.
_SELF_REFERENCE = re.compile(r'("([A-Z][A-Z0-9_]*)"\s*:\s*"[^"]*?)\$\{(?:env:)?\2\}')


def ask_for_unset(text: str, env: Mapping[str, str]) -> str:
    def blank(match: re.Match) -> str:
        name = match[1]
        # Or the config sets it itself.
        known = name in env or f'"{name}"' in text
        return match[0] if known else f"<{name}>"

    text = _SELF_REFERENCE.sub(
        lambda match: match[0] if match[2] in env else f"{match[1]}<{match[2]}>", text
    )
    return _REFERENCE.sub(blank, text)


class Blank(NamedTuple):
    text: str
    kind: str  # "folder", "path" for a file, or "value"


_BLANK_FOLDER = (
    r"(?:(?:(?:(?<!\w)[A-Z]:|~|\.{1,2})?[\\/]|(?<![\w.\\/-]))(?:[\w.-]{1,64}[\\/]){0,8}?path[\\/]to[\\/]"
    r"|(?:[A-Z]:[\\/]Users|/Users|/home)[\\/](?:username|you\b|your[\w-]*|<[^<>]+>))"
)
# A path that is a whole value may hold spaces; one inside a longer text ends at the first.
_BLANK_PATH = re.compile(
    rf"(?:^|(?<==)){_BLANK_FOLDER}(?:[^\s,:;\"']| (?!-))*|{_BLANK_FOLDER}[^\s,:;\"']*", re.I
)
_BLANK_VALUE = re.compile(r"<[^<>\s=][^<>]*>|\$?\{[A-Za-z][\w-]*\}|(?<![\w-])your[_-][\w-]+", re.I)
_FOLDER_WORDS = re.compile(r"folder|dir|path|repo(?!rt)|workspace|vault", re.I)


def _blanks_in(text: str) -> list[Blank]:
    found = []
    web = re.search(r"://[^/]", text)
    for match in () if web else _BLANK_PATH.finditer(text):
        last = re.split(r"[\\/]", match[0].rstrip("\\/"))[-1]
        found.append(Blank(match[0], "path" if re.search(r"\.\w{1,5}$", last) else "folder"))
    rest = text if web else _BLANK_PATH.sub(" ", text)
    for match in _BLANK_VALUE.finditer(rest):
        found.append(Blank(match[0], "folder" if _FOLDER_WORDS.search(match[0]) else "value"))
    return found


def blanks(entry: ParsedMcpEntry) -> list[Blank]:
    try:
        parts = parse_stdio_command(entry.url)[1:] if entry.is_stdio else [entry.url]
    except ValueError:
        return []
    # A server such as mcp-remote reads ${NAME} from the variables set for it.
    own = {f"${{{name}}}" for name in entry.headers or {}} if entry.is_stdio else set()
    found = dict.fromkeys(blank for part in parts for blank in _blanks_in(part))
    return [blank for blank in found if blank.text not in own]


def fill_blanks(entry: ParsedMcpEntry, values: Mapping[str, str]) -> ParsedMcpEntry:
    """One argument at a time, so a space in a value cannot split it."""
    wanted = {
        blank.text: values[blank.text].strip()
        for blank in blanks(entry)
        if values.get(blank.text, "").strip()
    }
    if not wanted:
        return entry
    # Longest first: YOUR_API_KEY also begins YOUR_API_KEY_SECRET.
    names = re.compile("|".join(map(re.escape, sorted(wanted, key = len, reverse = True))))

    def filled(part: str, encode: bool = False) -> str:
        return names.sub(
            lambda match: quote(wanted[match[0]], safe = ":") if encode else wanted[match[0]], part
        )

    if entry.is_stdio:
        program, *rest = parse_stdio_command(entry.url)
        entry.url = join_stdio_command([program, *map(filled, rest)])
    else:
        entry.url = filled(entry.url, encode = True)
    return entry


def parse_paste(
    text: str, env: Optional[Mapping[str, str]] = None
) -> tuple[list[ParsedMcpEntry], list[str]]:
    text = re.sub(r"^\s*```[\w-]*\s*\n|\n\s*```\s*$", "", text or "").strip().lstrip("\ufeff")
    if not text:
        return [], []
    if env is not None:
        text = ask_for_unset(text, env)
    config = _load_json(text) if re.match(r"[{\"/]", text) else None
    if config is None and "mcp_servers" in text:
        config = _load_toml(text)
    if config is not None:
        if any(isinstance(config.get(key), str) for key in ("url", "serverUrl", "httpUrl")) or (
            isinstance(config.get("command"), (str, list))
        ):
            entries, errors = parse_mcp_config({"mcpServers": {"App": config}}, env)
            for entry in entries:
                entry.display_name = (
                    _name_from_command(parse_stdio_command(entry.url))
                    if entry.is_stdio
                    else _name_from_url(entry.url)
                )
        else:
            entries, errors = parse_mcp_config(config, env)
            if errors == ["Config has no 'mcpServers' (or 'servers') object."]:
                errors = ["This config has no MCP servers in it."]
        return [_ask_for_placeholders(entry) for entry in entries], errors
    if text[0] in "{[":
        return [], ["This config is cut off or has a typo."]
    entry = _parse_line(text)
    return ([_ask_for_placeholders(entry)], []) if entry else ([], [_UNREADABLE])
