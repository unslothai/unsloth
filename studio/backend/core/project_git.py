# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0


import functools
import hashlib
import os
import re
import shutil
import signal
import stat
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Callable, Iterable, Optional
from urllib.parse import unquote

from core import project_files
from core.project_files import (
    GIT_AT_ONCE,
    ProjectPathError,
    _hidden_name,
    _together,
    _worktree_args,
    relative_parts,
)
from utils.log_redaction import redact_url_logins

LOCAL_SECONDS = 120.0
CHECKOUT_SECONDS = 600.0
NETWORK_SECONDS = 300.0
LOCK_SECONDS = 10.0
LARGE_FILE_BYTES = 50 * 1024 * 1024
DISCARD_MAX_BYTES = 200 * 1024 * 1024
MESSAGE_MAX_CHARS = 20000
LOG_PAGE = 100
LOG_MAX = 1000
LOG_SORTED_MAX = 50_000
FACES_MAX = 5000
SEARCH_MAX = 50_000
BRANCHES_MAX = 100
DRAFT_MAX_BYTES = 24 * 1024
DRAFT_MAX_FILES = 40
MIN_VERSION = (2, 27)
MERGE_VERSION = (2, 38)
PROTOCOLS = "https:http:ssh"
DISCARD_NOTE = "Changes discarded in Unsloth"

_ENV_KEYS = (
    "XDG_CONFIG_HOME",
    "XDG_RUNTIME_DIR",
    "SSH_AUTH_SOCK",
    "DBUS_SESSION_BUS_ADDRESS",
    "GH_CONFIG_DIR",
    "GH_TOKEN",
    "GITHUB_TOKEN",
    "GNUPGHOME",
    "TMPDIR",
    "TEMP",
    "TMP",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "COMSPEC",
    "PATHEXT",
    "USERNAME",
    "SYSTEMDRIVE",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "GIT_SSL_CAINFO",
    *(
        name
        for key in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")
        for name in (key, key.upper())
    ),
)
_FIXED_CONFIG = (
    "core.fsmonitor=false",
    "core.hooksPath=/dev/null",
    "core.quotePath=false",
    "gc.auto=0",
    "maintenance.auto=false",
    "log.showSignature=false",
    "protocol.ext.allow=never",
    "submodule.recurse=false",
    "push.recurseSubmodules=no",
    "fetch.recurseSubmodules=no",
    "user.useConfigOnly=true",
    "status.showUntrackedFiles=normal",
)
_FILTER_VARS = {"clean": "", "smudge": "", "process": "", "required": "false"}
_LFS_FILTER = {
    "clean": "git-lfs clean -- %f",
    "smudge": "git-lfs smudge -- %f",
    "process": "git-lfs filter-process",
    "required": "true",
}
_RUNS_PROGRAM = re.compile(
    r"gpg\.(.*\.)?program|gpg\.ssh\.defaultkeycommand|core\.(gitproxy|alternaterefscommand)"
    r"|remote\..*\.(uploadpack|receivepack|vcs)|merge\..*\.driver|hook\..*"
    r"|lfs\.(customtransfer\..*|extension\..*|standalonetransferagent)|include(if\..*)?\.path",
    re.DOTALL,
)
_REROUTES = re.compile(
    r"core\.sshcommand|remote\..*\.proxy(authmethod)?"
    r"|http\.(?!(.*\.)?(postbuffer|lowspeedlimit|lowspeedtime|maxrequests|version)$).*",
    re.DOTALL,
)
_SECRET = re.compile(
    r"\.env(rc|\.(?!(example|sample|template|dist|defaults?)\Z).+)?|.+\.env|[._]netrc|\.pypirc|\.git-credentials"
    r"|id_(rsa|dsa|ecdsa|ed25519)(_sk)?|.+\.(pem|key|p12|pfx|jks|keystore|ppk)|\.npmrc"
    r"|((application_default_)?credentials|service[-_]?account([-_]?key)?|client_secrets?(_.+)?|token)\.json|secrets\.toml",
    re.I,
)
_LINKS_ALLOWED = frozenset({"hooks", "info", "lfs", "modules", "worktrees"})
_HOOKS = ("pre-commit", "prepare-commit-msg", "commit-msg", "pre-push")
_OPERATIONS = {
    "MERGE_HEAD": "merge",
    "rebase-merge": "rebase",
    "rebase-apply": "rebase",
    "CHERRY_PICK_HEAD": "cherry-pick",
    "REVERT_HEAD": "revert",
}
_SHA = re.compile(r"\A[0-9a-f]{40}(?:[0-9a-f]{24})?\Z")
_GITHUB = re.compile(r"\A(?:(?:www\.)?github\.com|ssh\.github\.com:443)/([\w-]+/[\w.-]+)\Z", re.I)
_GITHUB_EMAIL = re.compile(r"\A(?:(\d+)\+.+|([A-Za-z0-9-]+))@users\.noreply\.github\.com\Z")
_PULL = re.compile(r"\(#(\d+)\)\Z|\AMerge pull request #(\d+) ")
_REMOTE_NAME = re.compile(r"\A[A-Za-z0-9_][\w./-]*\Z")
_EMPTY_TREES = {
    40: "4b825dc642cb6eb9a060e54bf8d69288fbee4904",
    64: "6ef19b41225c5369f1c104d45d8d85efa9b057b53b14b4b9b939dd74decc5321",
}


class GitRefused(Exception):
    def __init__(
        self,
        code: str,
        detail: str = "",
        paths: Iterable[str] = (),
    ):
        super().__init__(detail or code)
        self.code = code
        self.detail = detail
        self.paths = list(paths)


@dataclass(frozen = True)
class Repo:
    git: str
    root: str
    git_dir: str
    common: str
    config: tuple = _FIXED_CONFIG
    settings: dict = field(default_factory = dict)
    foreign_filters: frozenset = frozenset()
    known_filters: frozenset = frozenset()
    reroutes: tuple = ()

    @property
    def linked(self) -> bool:
        return self.git_dir != self.common


def _pointer(
    path: str,
    base: str,
    prefix: str = "",
) -> Optional[str]:
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            return None
        with open(path, encoding = "utf-8") as stream:
            text = stream.read(4097)
    except (OSError, UnicodeDecodeError):
        return None
    line = text.rstrip("\r\n")
    if len(text) > 4096 or "\n" in line or "\0" in line or not line.startswith(prefix):
        return None
    target = line[len(prefix) :].strip()
    return os.path.realpath(os.path.join(base, target)) if target else None


def _layout(root: str) -> Optional[tuple[str, str]]:
    dot_git = os.path.join(root, ".git")
    if os.path.islink(dot_git):
        return None
    if os.path.isdir(dot_git):
        common = git_dir = dot_git
        if os.path.lexists(os.path.join(dot_git, "commondir")):
            return None
    else:
        git_dir = _pointer(dot_git, root, "gitdir:")
        common = git_dir and _pointer(os.path.join(git_dir, "commondir"), git_dir)
        if (
            not common
            or os.path.dirname(git_dir) != os.path.join(common, "worktrees")
            or _pointer(os.path.join(git_dir, "gitdir"), git_dir) != os.path.realpath(dot_git)
        ):
            return None
    if not os.path.isfile(os.path.join(common, "HEAD")) or not all(
        os.path.isdir(os.path.join(common, name)) for name in ("objects", "refs")
    ):
        return None
    return git_dir, common


@functools.lru_cache(maxsize = 4)
def _probed_version(git: str) -> tuple:
    out = subprocess.run(
        [git, "version"],
        capture_output = True,
        timeout = 10,
        creationflags = project_files._CREATE_NO_WINDOW if os.name == "nt" else 0,
    ).stdout
    found = re.search(rb"(\d+)\.(\d+)", out)
    return (int(found[1]), int(found[2])) if found else ()


def _version(git: str) -> tuple:
    try:
        return _probed_version(git)
    except (OSError, subprocess.SubprocessError):
        return ()


def _stop(process: subprocess.Popen) -> None:
    if os.name == "nt":
        process.kill()
        process.wait()
        return
    for sig, grace in ((signal.SIGTERM, 5), (signal.SIGKILL, None)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass
        try:
            process.wait(grace)
            return
        except subprocess.TimeoutExpired:
            continue


@dataclass
class _Result:
    code: int
    out: bytes
    err: str

    @property
    def text(self) -> str:
        return self.out.decode("utf-8", "replace").strip()


def _env(root: str, extra: Optional[dict] = None) -> dict:
    env = project_files._git_env(root)
    env.update({key: os.environ[key] for key in _ENV_KEYS if key in os.environ})
    env.update(
        {
            "LC_ALL": "C",
            "GIT_ASKPASS": "",
            "GIT_EDITOR": ":",
            **(extra or {}),
        }
    )
    return env


def _run(
    repo: Repo,
    *args: str,
    data: Optional[bytes] = None,
    env: Optional[dict] = None,
    timeout: float = LOCAL_SECONDS,
    check: bool = True,
    network: bool = False,
) -> _Result:
    if network:
        env = {**(env or {}), "GIT_ALLOW_PROTOCOL": PROTOCOLS}
    flags = [part for item in repo.config for part in ("-c", item)]
    argv = [repo.git, *flags, *_worktree_args(repo.root), *args]
    with (
        tempfile.TemporaryFile() as given,
        tempfile.TemporaryFile() as out,
        tempfile.TemporaryFile() as err,
    ):
        given.write(data or b"")
        given.seek(0)
        process = subprocess.Popen(
            argv,
            cwd = repo.root,
            env = _env(repo.root, env),
            stdin = given,
            stdout = out,
            stderr = err,
            start_new_session = os.name != "nt",
            creationflags = project_files._CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            code = process.wait(timeout)
        except subprocess.TimeoutExpired:
            _stop(process)
            raise GitRefused("timeout") from None
        except BaseException:
            _stop(process)
            raise
        out.seek(0)
        err.seek(0)
        result = _Result(code, out.read(), _redact(err.read().decode("utf-8", "replace")).strip())
    if check and code != 0:
        raise _refusal(result.err or result.text)
    return result


def _redact(text: str) -> str:
    return redact_url_logins(text)


_REFUSALS = (
    ("taken", r"cannot lock ref '[^']*': '[^']*' exists; cannot create"),
    (
        "unreadable",
        r"open\(\".*\"\): Permission denied|[Uu]nable to (?:create|open|unlink|write)\b.*Permission denied"
        r"|insufficient permission for adding",
    ),
    ("remote_rules", r"\[remote rejected\]"),
    ("busy", r"index\.lock|Unable to create '.*\.lock'|cannot lock ref|could not lock config"),
    (
        "identity",
        r"Please tell me who you are|unable to auto-detect email|user\.useConfigOnly|empty ident name",
    ),
    ("rejected", r"\[rejected\]|non-fast-forward|fetch first"),
    ("diverged", r"Not possible to fast-forward|Diverging branches"),
    ("overwrite", r"would be overwritten by|untracked working tree files would be"),
    (
        "auth",
        r"Authentication failed|could not read (?:Username|Password)|Permission denied|terminal prompts disabled"
        r"|Host key verification failed|HTTP 40[13]|The requested URL returned error: 40[13]|Repository not found",
    ),
    (
        "network",
        r"Could not resolve host|Failed to connect|Connection (?:refused|timed out|reset|closed)"
        r"|Network is unreachable|Operation timed out|unable to access",
    ),
    ("transport", r"transport '.*' not allowed"),
    ("signing", r"gpg failed to sign|failed to write commit object"),
    ("worktree_dirty", r"contains modified or untracked files|is dirty"),
    ("worktree_locked", r"cannot remove a locked working tree"),
    ("elsewhere", r"already (?:checked out|used by worktree) at"),
    ("exists", r"already exists"),
)


def _refusal(text: str) -> GitRefused:
    for code, pattern in _REFUSALS:
        if re.search(pattern, text):
            paths = []
            if code == "overwrite":
                paths = [line.strip() for line in text.splitlines() if line.startswith("\t")]
            elif code == "unreadable":
                paths = re.findall(r'open\("(.*?)"\)', text)
            elif code == "remote_rules":
                said = re.findall(r"^remote:[ \t]*(\S.*?)\s*$", text, re.MULTILINE)
                text = "\n".join(said[:4]) or text[text.index("[remote rejected]") :]
            elif code == "auth" and re.search(r"'https://github\.com['/]", text, re.I):
                code = "sign_in"
            return GitRefused(code, text[-2000:], paths)
    return GitRefused("failed", text[-2000:])


def _config_entries(repo: Repo) -> list[tuple[str, str, str]]:
    fields = _run(repo, "config", "--list", "-z", "--show-scope", timeout = 10).out.decode(
        "utf-8", "surrogateescape"
    )
    parts = fields.split("\0")
    entries = []
    for scope, item in zip(parts[::2], parts[1::2]):
        key, _, value = item.partition("\n")
        if scope != "command":
            entries.append((scope, key, value))
    return entries


def _filter_config(defined: dict, own: dict) -> tuple[list[str], set]:
    config, foreign = [], set()
    for name in sorted({*defined, *own}):
        if "=" in name:
            raise GitRefused("config", f"filter.{name}")
        values = defined.get(name)
        mine = own.get(name, {})
        if values is None and all(_LFS_FILTER.get(var) == mine[var] for var in mine):
            values = mine
        if values is None or ("process" in mine and "process" not in values):
            foreign.add(name)
            values = _FILTER_VARS
        config += [
            f"filter.{name}.{var}={values.get(var, off)}"
            for var, off in _FILTER_VARS.items()
            if var in values or var in mine
        ]
    return config, foreign


def open_repo(root: str) -> Repo:
    root = os.path.realpath(root)
    git = shutil.which("git")
    layout = _layout(root)
    if not git or layout is None or _version(git) < MIN_VERSION:
        raise GitRefused("unsupported")
    base = Repo(git, root, *layout)
    helpers, options, defined, own, settings, reroutes = [], [], {}, {}, {}, []
    ssh = None
    for scope, key, value in _config_entries(base):
        trusted = scope not in ("local", "worktree")
        settings[key] = value
        found = re.fullmatch(r"filter\.(.+)\.(clean|smudge|process|required)", key, re.DOTALL)
        if found:
            (defined if trusted else own).setdefault(found[1], {})[found[2]] = value
        elif re.fullmatch(r"credential\.(.*\.)?helper", key, re.DOTALL):
            if trusted and "=" not in key:
                helpers.append(f"{key}={value}")
        elif key == "push.pushoption":
            if trusted:
                options.append(f"{key}={value}")
        elif not trusted and _RUNS_PROGRAM.fullmatch(key):
            raise GitRefused("config", key)
        elif not trusted and _REROUTES.fullmatch(key):
            reroutes.append(key)
        elif key == "core.sshcommand":
            ssh = value
    filters, foreign = _filter_config(defined, own)
    config = [
        *_FIXED_CONFIG,
        f"core.sshCommand={ssh or 'ssh -oBatchMode=yes'}",
        "credential.helper=",
        *helpers,
        "push.pushOption=",
        *options,
        *filters,
    ]
    return Repo(
        git,
        root,
        *layout,
        config = tuple(config),
        settings = settings,
        foreign_filters = frozenset(foreign),
        known_filters = frozenset({*defined, *own} - foreign),
        reroutes = tuple(reroutes),
    )


def _has_links(repo: Repo) -> bool:
    for top in {repo.git_dir, repo.common}:
        pending = [top]
        while pending:
            folder = pending.pop()
            with os.scandir(folder) as entries:
                for entry in entries:
                    if folder == top and entry.name in _LINKS_ALLOWED:
                        continue
                    if entry.is_symlink():
                        return True
                    if entry.is_dir() and (folder != top or entry.name != "objects"):
                        pending.append(entry.path)
    return False


_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


@contextmanager
def writing(root: str, busy = None):
    repo = open_repo(root)
    if _has_links(repo):
        raise GitRefused("unsupported")
    with _locks_guard:
        lock = _locks.setdefault(repo.common, threading.Lock())
    if not lock.acquire(timeout = LOCK_SECONDS):
        raise GitRefused("busy")
    try:
        if busy is not None and busy(repo.root):
            raise GitRefused("tools_busy")
        yield repo
    finally:
        lock.release()


def operation(repo: Repo) -> Optional[str]:
    for name, label in _OPERATIONS.items():
        if os.path.lexists(os.path.join(repo.git_dir, name)):
            return label
    return None


@dataclass
class _Status:
    head: Optional[str]
    branch: Optional[str]
    upstream: Optional[str]
    ahead: int
    behind: int
    files: dict
    new: set
    before: dict


def _status(repo: Repo) -> _Status:
    out = _run(
        repo,
        "status",
        "--porcelain=v2",
        "--branch",
        "-z",
        "--no-renames",
        "--untracked-files=all",
        "--ignore-submodules=dirty",
    ).out.decode("utf-8", "surrogateescape")
    found = _Status(None, None, None, 0, 0, {}, set(), {})
    for line in out.split("\0"):
        kind, _, rest = line.partition(" ")
        if kind == "#":
            key, _, value = rest.partition(" ")
            if key == "branch.oid" and value != "(initial)":
                found.head = value
            elif key == "branch.head" and value != "(detached)":
                found.branch = value
            elif key == "branch.upstream":
                found.upstream = value
            elif key == "branch.ab":
                found.ahead, found.behind = (int(part[1:]) for part in value.split())
        elif kind == "?":
            if not rest.endswith("/"):
                if rest not in found.files:
                    found.new.add(rest)
                found.files[rest] = "untracked"
                found.before.setdefault(rest, "")
        elif kind == "1":
            fields = rest.split(" ", 7)
            found.files[fields[7]] = project_files.change_status(fields[0].replace(".", " "))
            if fields[2] == "000000":
                found.new.add(fields[7])
            if fields[1].startswith("N"):
                found.before[fields[7]] = " ".join(fields[2:3] + fields[4:6])
        elif kind == "u":
            found.files[rest.split(" ", 9)[9]] = "conflicted"
    return found


def untracked_folders(root: str, folders: list[str]) -> list[str]:
    options = ("--no-literal-pathspecs", "--icase-pathspecs")
    listed = _run(open_repo(root), *options, "ls-files", "-z", "--", *folders)
    tracked = listed.text.casefold().split("\0")
    return [
        folder
        for folder in folders
        if not any(f"{path}/".startswith(f"{folder}/".casefold()) for path in tracked)
    ]


def _hidden(path: str) -> bool:
    return any(_hidden_name(part) for part in path.split("/"))


def _left_out(repo: Repo, status: _Status) -> tuple[list[str], list[str], list[str]]:
    large, secret = [], []
    # Unsorted: cut at the same place as the changes list, so none on it is missed.
    for path in status.files:
        if path not in status.new or status.files[path] == "deleted" or _hidden(path):
            continue
        if _SECRET.fullmatch(path.rpartition("/")[2]):
            secret.append(path)
            continue
        with suppress(OSError):
            if os.lstat(os.path.join(repo.root, path)).st_size > LARGE_FILE_BYTES:
                large.append(path)
    sources = []
    if status.head and (large or secret) and "deleted" in status.files.values():
        args = ("diff", *project_files._DIFF_FLAGS, "-M", "--diff-filter=R", "--name-status", "-z")
        fields = _run(repo, *args, "HEAD", "--").out.decode("utf-8", "surrogateescape").split("\0")
        left = {*large, *secret}
        sources = [old for old, new in zip(fields[1::3], fields[2::3]) if new in left]
    return large, secret, sources


def _stamps(repo: Repo, status: _Status) -> dict[str, str]:
    """A file with the same stamp as before still has the same uncommitted diff."""

    @functools.lru_cache(maxsize = None)
    def on_disk(path: str) -> str:
        try:
            now = os.lstat(os.path.join(repo.root, path))
        except OSError:
            return "gone"
        return f"{now.st_mode} {now.st_size} {now.st_mtime_ns} {now.st_ctime_ns} {now.st_ino}"

    # Deleted and new files decide renames; attributes and settings change how files compare.
    renames = [
        f"{path} {was}" for path, was in status.before.items() if status.files[path] == "deleted"
    ]
    if renames:
        renames += [on_disk(path) for path in status.new if status.files[path] != "untracked"]
    shared = [
        on_disk(".gitattributes"),
        *(on_disk(os.path.join(repo.common, name)) for name in ("info/attributes", "config")),
    ]
    stamps = {}
    for path, was in list(status.before.items())[: project_files.CHANGES_MAX]:
        parts = [status.files[path], was, on_disk(path), *shared]
        parts += [
            on_disk(f"{path[:at]}/.gitattributes") for at, mark in enumerate(path) if mark == "/"
        ]
        if path in status.new:
            parts += renames
        found = hashlib.blake2b(_packed(parts), digest_size = 8).hexdigest()
        with suppress(UnicodeEncodeError):
            path.encode()
            stamps[path] = found
    return stamps


def _expect(repo: Repo, status: _Status, head: Optional[str]) -> None:
    if head != status.head:
        raise GitRefused("changed")
    current = operation(repo)
    if current:
        raise GitRefused("operation", current)


def _chosen(status: _Status, paths: Optional[list[str]]) -> list[str]:
    if paths is None:
        found = [path for path in status.files if not _hidden(path)]
    else:
        wanted = set(paths)
        found = [path for path in status.files if path in wanted and not _hidden(path)]
    if not found:
        raise GitRefused("nothing")
    conflicted = [path for path in found if status.files[path] == "conflicted"]
    if conflicted:
        raise GitRefused("conflicts", paths = conflicted)
    return found


def _packed(paths: Iterable[str]) -> bytes:
    return "\0".join(paths).encode("utf-8", "surrogateescape")


_FROM_STDIN = ("--pathspec-from-file=-", "--pathspec-file-nul")


def _refuse_filtered(repo: Repo, paths: list[str]) -> None:
    fields = _run(repo, "check-attr", "-z", "--stdin", "filter", data = _packed(paths) + b"\0").out
    parts = fields.decode("utf-8", "surrogateescape").split("\0")
    for path, value in zip(parts[::3], parts[2::3]):
        if value in repo.foreign_filters or (value == "lfs" and value not in repo.known_filters):
            raise GitRefused("lfs" if value == "lfs" else "filter", value, [path])


def _network(repo: Repo) -> None:
    if repo.reroutes:
        raise GitRefused("config", repo.reroutes[0])


def _checkout_ready(repo: Repo) -> None:
    if repo.foreign_filters:
        raise GitRefused("filter", sorted(repo.foreign_filters)[0])
    _network(repo)


def _shown_url(url: str) -> str:
    if "://" in url:
        scheme, url = url.split("://", 1)
        # Git decodes an ssh URL; curl also ends a host at "?" or "#".
        web = scheme.lower() in ("http", "https")
        url = url if web else unquote(url)
        host = re.match(r"[^/?#]*" if web else r"[^/]*", url)[0]
        url = host.rpartition("@")[2] + url[len(host) :]
    elif re.match(r"[^/\\]+:", url) and not re.match(r"[A-Za-z]:[\\/]", url):
        host, _, path = url.partition(":")
        url = f"{host.rpartition('@')[2]}/{path.lstrip('/')}"
    return url.removesuffix("/").removesuffix(".git")


def _push_remote(repo: Repo, branch: str) -> Optional[str]:
    names = [
        key[len("remote.") : -len(".url")]
        for key in repo.settings
        if key.startswith("remote.") and key.endswith(".url")
    ]
    names = [name for name in names if _REMOTE_NAME.match(name)]
    for name in (
        repo.settings.get(f"branch.{branch}.pushremote"),
        repo.settings.get("remote.pushdefault"),
        repo.settings.get(f"branch.{branch}.remote"),
    ):
        if name and name != ".":
            return name if name in names else None
    if "origin" in names:
        return "origin"
    return names[0] if len(names) == 1 else None


def _destination(repo: Repo, remote: str) -> str:
    urls = _run(repo, "remote", "get-url", "--push", "--all", remote).text.splitlines()
    return ", ".join(_shown_url(url) for url in urls)


def _count(repo: Repo, *args: str) -> int:
    found = _run(repo, "rev-list", "--count", *args, check = False)
    return int(found.text) if found.code == 0 and found.text.isdigit() else 0


def _ref_exists(repo: Repo, ref: str) -> bool:
    return _run(repo, "rev-parse", "--verify", "-q", ref, check = False).code == 0


def _hooks(repo: Repo) -> bool:
    folder = repo.settings.get("core.hookspath")
    folder = (
        os.path.join(repo.root, os.path.expanduser(folder))
        if folder
        else os.path.join(repo.common, "hooks")
    )
    return any(os.access(os.path.join(folder, name), os.X_OK) for name in _HOOKS)


def _pushed(repo: Repo, sha: str) -> bool:
    """Rev-list rather than ``--contains``, which walks once per remote branch."""
    one = ("rev-list", "--max-count=1")
    missing = _run(repo, *one, sha, "--not", "--remotes", "--", check = False)
    if missing.code == 0 and not missing.text:
        return True
    # That walk can stop too early when commit dates run backwards; one for its children cannot.
    child = _run(repo, *one, "--ancestry-path", "--remotes", "--not", sha, "--", check = False)
    if missing.code == 0 and child.code == 0:
        return bool(child.text)
    # Both give up on a broken remote ref, which this one skips.
    return bool(_run(repo, "for-each-ref", "--count=1", f"--contains={sha}", "refs/remotes").text)


def _last_commit(repo: Repo) -> dict:
    sha, parents, subject = (
        _run(repo, "log", "-1", "--format=%H%x00%P%x00%s")
        .out.decode("utf-8", "replace")
        .split("\0")
    )
    return {
        "sha": sha,
        "subject": subject.strip(),
        "undoable": len(parents.split()) == 1 and not _pushed(repo, sha),
    }


def _has_identity(repo: Repo) -> bool:
    return all(
        _run(repo, "var", who, check = False).code == 0
        for who in ("GIT_AUTHOR_IDENT", "GIT_COMMITTER_IDENT")
    )


def set_identity(repo: Repo, name: str, email: str) -> None:
    name, email = name.strip(), email.strip()
    if (
        not name
        or not re.fullmatch(r"[^\s@<>]+@[^\s@<>]+", email)
        or re.search(r"[<>\x00-\x1f]", name)
    ):
        raise GitRefused("identity")
    _run(repo, "config", "--local", "user.name", name)
    _run(repo, "config", "--local", "user.email", email)


def _rewritten(repo: Repo, ref: str) -> bool:
    last = _run(repo, "merge-base", "--fork-point", ref, "HEAD", check = False).text
    kept = _run(repo, "merge-base", "--is-ancestor", last, ref, check = False) if last else None
    return kept is not None and kept.code == 1


def _tracked(repo: Repo, status: _Status, remote: Optional[str]) -> tuple[bool, int, int, bool]:
    ref = f"refs/remotes/{remote}/{status.branch}"
    known = bool(remote) and _ref_exists(repo, ref)
    ahead = incoming = 0
    if remote and status.head:
        ahead = _count(repo, "HEAD", "--not", ref if known else f"--remotes={remote}")
        incoming = _count(repo, ref, "--not", "HEAD") if known else 0
    return known, ahead, incoming, bool(ahead and incoming) and _rewritten(repo, ref)


def state(root: str) -> dict:
    repo = open_repo(root)
    status, identity = _together(partial(_status, repo), partial(_has_identity, repo))
    branch = status.branch
    remote = _push_remote(repo, branch) if branch else None
    main = ("symbolic-ref", "-q", "--short", f"refs/remotes/{remote or 'origin'}/HEAD")
    tracked, default, left_out, url, last = _together(
        partial(_tracked, repo, status, remote),
        partial(_run, repo, *main, check = False),
        partial(_left_out, repo, status),
        lambda: _destination(repo, remote) if remote else None,
        lambda: _last_commit(repo) if status.head else None,
    )
    known, ahead, incoming, rewritten = tracked
    behind = status.behind
    if status.ahead and status.upstream != f"{remote}/{branch}":
        behind = 0
    if known and not status.upstream:
        behind = incoming
    large, secret, sources = left_out
    return {
        "branch": branch,
        "head": status.head,
        "remote": remote,
        "remoteUrl": url,
        "published": known,
        "upstream": status.upstream,
        "ahead": ahead,
        "behind": behind,
        "incoming": incoming,
        "canUpdate": _version(repo.git) >= MERGE_VERSION,
        "rewritten": rewritten,
        "mainBranch": bool(branch) and branch in {default.text.partition("/")[2], "main", "master"},
        "operation": operation(repo),
        "conflicts": sum(kind == "conflicted" for kind in status.files.values()),
        "changed": sum(not _hidden(path) for path in status.files),
        "hidden": sum(_hidden(path) for path in status.files),
        "large": large[: project_files.CHANGES_MAX],
        "secret": secret[: project_files.CHANGES_MAX],
        "leftOut": len(large) + len(secret) + len(sources),
        "hooks": _hooks(repo),
        "identity": identity,
        "worktree": repo.linked,
        "last": last,
        "stamps": _stamps(repo, status),
    }


@contextmanager
def _own_index(repo: Repo, head: Optional[str]):
    folder = tempfile.mkdtemp(prefix = "unsloth-git-")
    try:
        env = {"GIT_INDEX_FILE": os.path.join(folder, "index")}
        if head:
            with suppress(OSError):
                shutil.copy2(os.path.join(repo.git_dir, "index"), env["GIT_INDEX_FILE"])
        _run(repo, "read-tree", *(["--reset", head] if head else ["--empty"]), env = env)
        yield folder, env
    finally:
        shutil.rmtree(folder, ignore_errors = True)


def commit(repo: Repo, message: str, paths: Optional[list[str]], head: Optional[str]) -> dict:
    message = message.strip()[:MESSAGE_MAX_CHARS]
    if not message:
        raise GitRefused("message")
    status = _status(repo)
    _expect(repo, status, head)
    if not status.branch:
        raise GitRefused("detached")
    if paths is None:
        left = {path for found in _left_out(repo, status) for path in found}
        paths = [path for path in status.files if path not in left]
    chosen = _chosen(status, paths)
    _refuse_filtered(repo, chosen)
    if not _has_identity(repo):
        raise GitRefused("identity")
    gone = [path for path in chosen if status.files[path] == "deleted"]
    here = [path for path in chosen if status.files[path] != "deleted"]
    with _own_index(repo, status.head) as (folder, env):
        if gone:
            _run(
                repo, "update-index", "--force-remove", "-z", "--stdin", data = _packed(gone), env = env
            )
        if here:
            _run(repo, "add", "--all", "--force", *_FROM_STDIN, data = _packed(here), env = env)
        tree = _run(repo, "write-tree", env = env).text
        if status.head and tree == _run(repo, "rev-parse", "HEAD^{tree}").text:
            raise GitRefused("nothing")
        if os.path.lexists(os.path.join(repo.git_dir, "index.lock")):
            raise GitRefused("busy")
        note = os.path.join(folder, "message")
        with open(note, "w", encoding = "utf-8", newline = "\n") as stream:
            stream.write(message + "\n")
        _run(repo, "commit", "-q", "--cleanup=whitespace", f"--file={note}", env = env)
    _run(repo, "reset", "-q", *_FROM_STDIN, data = _packed(chosen), check = False)
    return {**_last_commit(repo), "files": len(chosen)}


def undo_commit(repo: Repo, head: str) -> dict:
    status = _status(repo)
    _expect(repo, status, head)
    if not status.head or not _last_commit(repo)["undoable"]:
        raise GitRefused("shared")
    message = _run(repo, "log", "-1", "--format=%B").text
    _run(repo, "reset", "-q", "--soft", "HEAD~1")
    return {"message": message}


def _sends_lfs(repo: Repo, remote: str) -> bool:
    if os.path.isdir(os.path.join(repo.common, "lfs")):
        return True
    if not repo.settings.get("lfs.storage"):
        return False
    # That folder may be shared by several repositories, so only the commits can tell.
    names = ("log", "--root", "-z", "--format=", "--name-only", "HEAD", "--not")
    paths = _run(repo, *names, f"--remotes={remote}").out
    fields = _run(repo, "check-attr", "-z", "--stdin", "filter", data = paths).out
    return b"lfs" in fields.split(b"\0")[2::3]


def push(repo: Repo, branch: str, head: str, url: str) -> dict:
    status = _status(repo)
    if status.branch != branch or status.head != head:
        raise GitRefused("changed")
    _network(repo)
    remote = _push_remote(repo, branch)
    if not remote:
        raise GitRefused("no_remote")
    if _destination(repo, remote) != url:
        raise GitRefused("changed")
    if _sends_lfs(repo, remote):
        raise GitRefused("lfs_push")
    try:
        _run(
            repo,
            "push",
            "--no-follow-tags",
            *([] if status.upstream else ["--set-upstream"]),
            remote,
            f"refs/heads/{branch}:refs/heads/{branch}",
            timeout = NETWORK_SECONDS,
            network = True,
        )
    except GitRefused as exc:
        if exc.code == "rejected":
            with suppress(GitRefused):
                _fetch(repo, remote, branch)
        raise
    copy = f"refs/remotes/{remote}/{branch}"
    if _run(repo, "rev-parse", "--verify", "-q", copy, check = False).text != head:
        _run(repo, "update-ref", copy, head)
    return {"remote": remote}


def _fetch(
    repo: Repo,
    remote: str,
    branch: str = "",
) -> None:
    asked = _run(repo, "config", "--get-all", f"remote.{remote}.fetch", check = False).text
    specs = [line.lstrip("+").partition(":")[::2] for line in asked.splitlines()]
    prune = ["--prune", "--no-prune-tags"]
    if not all(target.startswith(f"refs/remotes/{remote}/") for _, target in specs):
        prune = []
    _run(repo, "fetch", "-q", *prune, remote, timeout = NETWORK_SECONDS, network = True)
    sources = {source for source, _ in specs}
    if not branch or sources & {"refs/heads/*", f"refs/heads/{branch}"}:
        return
    spec = f"+refs/heads/{branch}:refs/remotes/{remote}/{branch}"
    with suppress(GitRefused):
        _run(repo, "fetch", "-q", remote, spec, timeout = NETWORK_SECONDS, network = True)


def _move_to(repo: Repo, commit: str) -> None:
    _run(
        repo,
        "merge",
        "-q",
        "--ff-only",
        "--no-autostash",
        "--no-overwrite-ignore",
        commit,
        timeout = CHECKOUT_SECONDS,
        network = True,
    )


def fetch(repo: Repo) -> dict:
    branch = _status(repo).branch or ""
    _network(repo)
    remotes = {_push_remote(repo, branch), repo.settings.get(f"branch.{branch}.remote")}
    remotes = [name for name in remotes if name and _REMOTE_NAME.match(name)]
    if not remotes:
        raise GitRefused("no_remote")
    for remote in remotes:
        _fetch(repo, remote, branch)
    return {"remotes": len(remotes)}


def pull(repo: Repo, branch: str) -> dict:
    status = _status(repo)
    if status.branch != branch:
        raise GitRefused("changed")
    _expect(repo, status, status.head)
    _checkout_ready(repo)
    remote, source = repo.settings.get(f"branch.{branch}.remote", ""), "@{upstream}"
    if not status.upstream:
        remote = _push_remote(repo, branch) or ""
        source = f"refs/remotes/{remote}/{branch}"
    if not _REMOTE_NAME.match(remote) or not (status.upstream or _ref_exists(repo, source)):
        raise GitRefused("no_remote")
    _fetch(repo, remote, branch)
    _move_to(repo, source)
    return {"commits": _count(repo, "HEAD", "--not", status.head) if status.head else 0}


def _merged(repo: Repo, ours: str, theirs: str, message: str) -> str:
    done = _run(
        repo,
        "merge-tree",
        "--write-tree",
        "--name-only",
        "--no-messages",
        "-z",
        ours,
        theirs,
        timeout = CHECKOUT_SECONDS,
        check = False,
        network = True,
    )
    tree, *paths = done.out.decode("utf-8", "replace").rstrip("\0").split("\0")
    if done.code == 1:
        raise GitRefused("merge_conflicts", paths = paths)
    if done.code != 0:
        raise _refusal(done.err)
    signed = _run(repo, "config", "--type=bool", "--get", "commit.gpgsign", check = False).text
    return _run(
        repo,
        "commit-tree",
        tree,
        *("-p", ours, "-p", theirs),
        *(["-S"] if signed == "true" else []),
        *("-m", message),
    ).text


def update(repo: Repo, branch: str, head: str) -> dict:
    status = _status(repo)
    if status.branch != branch:
        raise GitRefused("changed")
    _expect(repo, status, head)
    _checkout_ready(repo)
    remote = _push_remote(repo, branch)
    ref = f"refs/remotes/{remote}/{branch}"
    if remote:
        _fetch(repo, remote, branch)
    if not remote or not _ref_exists(repo, ref):
        raise GitRefused("no_remote")
    theirs = _run(repo, "rev-parse", ref).text
    brought = _count(repo, theirs, "--not", head)
    if brought and _count(repo, head, "--not", theirs):
        if _version(repo.git) < MERGE_VERSION:
            raise GitRefused("diverged")
        if _rewritten(repo, ref):
            raise GitRefused("rewritten")
        note = f"Merge remote-tracking branch '{remote}/{branch}' into {branch}"
        _move_to(repo, _merged(repo, head, theirs, note))
    elif brought:
        _move_to(repo, theirs)
    return {"commits": brought}


def _real_file(
    repo: Repo,
    path: str,
    create: bool = False,
) -> str:
    *folders, name = path.split("/")
    if _hidden(path) or not name or (os.name == "nt" and re.search(r"[\\:]", path)):
        raise ProjectPathError(path)
    current = repo.root
    for part in folders:
        if part in ("", ".", "..") or part.lower() == ".git":
            raise ProjectPathError(path)
        current = os.path.join(current, part)
        if create and not os.path.lexists(current):
            os.mkdir(current)
        if os.path.islink(current) or not os.path.isdir(current):
            raise ProjectPathError(path)
    return os.path.join(current, name)


def _delete_files(repo: Repo, paths: Iterable[str]) -> None:
    for path in paths:
        try:
            target = _real_file(repo, path)
            os.unlink(target)
            folder = os.path.dirname(target)
            while folder != repo.root:
                os.rmdir(folder)
                folder = os.path.dirname(folder)
        except (OSError, ProjectPathError):
            continue


def _hash_files(repo: Repo, paths: list[str]) -> list[tuple[str, str, str]]:
    found, plain = [], []
    for path in paths:
        target = _real_file(repo, path)
        mode = os.lstat(target).st_mode
        if stat.S_ISLNK(mode):
            link = os.fsencode(os.readlink(target))
            found.append(
                ("120000", _run(repo, "hash-object", "-w", "--stdin", data = link).text, path)
            )
        else:
            plain.append((path, "100755" if mode & stat.S_IXUSR else "100644"))
    if plain:
        names = [
            '"' + path.replace("\\", "\\\\").replace('"', '\\"') + '"' if path[0] == '"' else path
            for path, _ in plain
        ]
        blobs = _run(
            repo,
            "hash-object",
            "-w",
            "--no-filters",
            "--stdin-paths",
            data = "\n".join([*names, ""]).encode("utf-8", "surrogateescape"),
        ).text.split()
        found += [(mode, blob, path) for (path, mode), blob in zip(plain, blobs)]
    return found


def _in_the_way(repo: Repo, path: str) -> bool:
    *folders, _ = path.split("/")
    current = repo.root
    for part in folders:
        current = os.path.join(current, part)
        if os.path.lexists(current) and (os.path.islink(current) or not os.path.isdir(current)):
            return True
    target = os.path.join(repo.root, path)
    return os.path.isdir(target) and not os.path.islink(target) and bool(os.listdir(target))


def _by_folded(paths: Iterable[str]) -> dict:
    return {path.casefold(): path for path in paths}


def _recased(repo: Repo, path: str, others: dict) -> bool:
    other = others.get(path.casefold(), path)
    if other == path:
        return False
    try:
        return os.path.samefile(os.path.join(repo.root, path), os.path.join(repo.root, other))
    except OSError:
        return False


def _holds_only(repo: Repo, path: str, gone: dict) -> bool:
    top = os.path.join(repo.root, path)
    if os.path.islink(top) or not os.path.isdir(top):
        return False
    for folder, folders, files in os.walk(top):
        if not folders and not files:
            return False
        links = [name for name in folders if os.path.islink(os.path.join(folder, name))]
        for name in [*files, *links]:
            rel = os.path.relpath(os.path.join(folder, name), repo.root).replace(os.sep, "/")
            if gone.get(rel.casefold()) != rel:
                return False
    return True


def _raw_changes(repo: Repo, *args: str) -> dict:
    fields = (
        _run(repo, *args, "-z", "--raw", "--no-renames", "--no-abbrev")
        .out.decode("utf-8", "surrogateescape")
        .split("\0")
    )
    return {path: meta.lstrip(":").split(" ") for meta, path in zip(fields[::2], fields[1::2])}


def _staged(repo: Repo) -> dict:
    return _raw_changes(repo, "diff-index", "--cached", "HEAD")


def _set_entries(
    repo: Repo,
    entries: list[str],
    env: Optional[dict] = None,
) -> None:
    flags = ("--add", "--replace", "-z", "--index-info")
    _run(repo, "update-index", *flags, data = _packed(entries) + b"\0", env = env)


def discard(repo: Repo, paths: Optional[list[str]], head: Optional[str]) -> dict:
    status = _status(repo)
    _expect(repo, status, head)
    if not status.head:
        raise GitRefused("nothing")
    size, chosen, present = 0, [], []
    picked = _chosen(status, paths)
    here = _by_folded(path for path in picked if status.files[path] != "deleted")
    for path in picked:
        if status.files[path] == "deleted" and _recased(repo, path, here):
            chosen.append(path)
            continue
        try:
            info = os.lstat(_real_file(repo, path))
        except (OSError, ProjectPathError):
            chosen.append(path)
            continue
        if status.files[path] == "deleted" or not stat.S_ISDIR(info.st_mode):
            chosen.append(path)
        if not stat.S_ISDIR(info.st_mode):
            present.append(path)
            size += info.st_size
    if not chosen:
        raise GitRefused("nothing")
    if size > DISCARD_MAX_BYTES:
        raise GitRefused("too_large")
    _refuse_filtered(repo, chosen)
    if "lfs" in repo.known_filters:
        _network(repo)
    kept = set(present)
    entries = [f"0 {'0' * len(status.head)}\t{path}" for path in chosen if path not in kept]
    entries += [f"{mode} {blob}\t{path}" for mode, blob, path in _hash_files(repo, present)]
    wanted = set(chosen)
    staged = [
        f"{meta[1]} {meta[3]}\t{path}" for path, meta in _staged(repo).items() if path in wanted
    ]
    with _own_index(repo, status.head) as (_, env):
        env.update(
            {
                f"GIT_{who}_{part}": value
                for who in ("AUTHOR", "COMMITTER")
                for part, value in (("NAME", "Unsloth"), ("EMAIL", "unsloth@localhost"))
            }
        )

        def keep(entries: list[str], *parents: str) -> str:
            _set_entries(repo, entries, env)
            tree = _run(repo, "write-tree", env = env).text
            above = [part for parent in parents for part in ("-p", parent)]
            return _run(repo, "commit-tree", tree, *above, "-m", DISCARD_NOTE, env = env).text

        parents = [status.head]
        if staged:
            parents.append(keep(staged, status.head))
            _run(repo, "read-tree", "--reset", status.head, env = env)
        saved = keep(entries, *parents)
    added = [path for path in chosen if path in status.new]
    back = [path for path in chosen if path not in status.new]
    if added:
        _run(repo, "reset", "-q", *_FROM_STDIN, data = _packed(added), check = False)
        _delete_files(repo, [path for path in added if path in kept])
    back = [path for path in back if not _in_the_way(repo, path)]
    if back:
        _run(
            repo,
            "checkout",
            "-q",
            "HEAD",
            *_FROM_STDIN,
            data = _packed(back),
            timeout = CHECKOUT_SECONDS,
            check = False,
        )
    left = _status(repo).files
    return {"saved": saved, "failed": [path for path in chosen if path in left]}


def _as_saved(repo: Repo, path: str, meta: list[str]) -> bool:
    try:
        target = _real_file(repo, path)
        found = None if os.path.isdir(target) else _hash_files(repo, [path])[0][:2]
    except (OSError, ProjectPathError):
        found = None
    return found == (None if meta[4] == "D" else (meta[1], meta[3]))


def _blobs(repo: Repo, names: Iterable[str]) -> dict:
    wanted = list(dict.fromkeys(names))
    out = _run(repo, "cat-file", "--batch", data = "\n".join([*wanted, ""]).encode()).out
    found, at = {}, 0
    for name in wanted:
        end = out.index(b"\n", at)
        size = out[at:end].split()[-1]
        if not size.isdigit():
            raise GitRefused("changed")
        at = end + 1 + int(size)
        found[name] = out[end + 1 : at]
        at += 1
    return found


def restore(repo: Repo, saved: str) -> dict:
    if (
        not _SHA.match(saved)
        or _run(repo, "log", "-1", "--format=%s", saved, "--", check = False).text != DISCARD_NOTE
    ):
        raise GitRefused("changed")
    changed = _raw_changes(repo, "diff-tree", "-r", f"{saved}^", saved)
    status = _status(repo)
    gone = _by_folded(path for path, meta in changed.items() if meta[4] == "D")
    moved = _raw_changes(repo, "diff-tree", "-r", f"{saved}^", "HEAD")
    staged = {}
    if _ref_exists(repo, f"{saved}^2"):
        staged = _raw_changes(repo, "diff-tree", "-r", f"{saved}^", f"{saved}^2")
    since = [path for path in staged if path in moved and path not in changed]
    for path, meta in list(changed.items()):
        if path not in status.files and path not in moved:
            there = meta[4] == "A" and os.path.lexists(os.path.join(repo.root, path))
            if not there or _recased(repo, path, gone) or _holds_only(repo, path, gone):
                continue
        if _as_saved(repo, path, meta):
            del changed[path]
        else:
            since.append(path)
    if since:
        raise GitRefused("changed", paths = since)
    blobs = _blobs(repo, (meta[3] for meta in changed.values() if meta[4] != "D"))
    _delete_files(repo, [path for path, meta in changed.items() if meta[4] == "D"])
    for path, (_, mode, _, blob, letter) in changed.items():
        if letter == "D":
            continue
        data = blobs[blob]
        target = _real_file(repo, path, create = True)
        if letter != "A":
            os.unlink(target)
        if mode == "120000":
            os.symlink(os.fsdecode(data), target)
            continue
        with open(target, "xb") as stream:
            stream.write(data)
        if mode == "100755":
            os.chmod(target, os.stat(target).st_mode | 0o111)
    if staged:
        kept = {*_staged(repo), *moved}
        entries = [f"{m[1]} {m[3]}\t{path}" for path, m in staged.items() if path not in kept]
        if entries:
            _set_entries(repo, entries)
    return {"files": len(changed)}


def branches(root: str, query: str = "") -> dict:
    repo = open_repo(root)
    out = _run(
        repo,
        "for-each-ref",
        "--sort=-committerdate",
        "--format=%(refname)%00%(HEAD)%00%(committerdate:unix)%00%(worktreepath)%00%(symref)",
        "refs/heads",
        "refs/remotes",
    ).out.decode("utf-8", "replace")
    wanted = query.strip().casefold()
    local, remote = [], []
    for line in out.split("\n")[:-1]:
        ref, here, date, path, symref = line.split("\0")
        name = ref.split("/", 2)[2]
        if symref:
            continue
        entry = {"name": name, "date": int(date or 0), "current": here == "*"}
        if ref.startswith("refs/heads/"):
            elsewhere = path and os.path.realpath(path) != repo.root
            local.append({**entry, "worktree": path if elsewhere else None})
        else:
            remote.append({**entry, "remote": name.partition("/")[0]})
    have = {entry["name"] for entry in local}
    found = [*local, *(entry for entry in remote if entry["name"].partition("/")[2] not in have)]
    found = [entry for entry in found if wanted in entry["name"].casefold()]

    def rank(entry: dict) -> tuple:
        name = entry["name"].casefold()
        short = name.partition("/")[2] if "remote" in entry else name
        return wanted not in (name, short), not entry["current"]

    found.sort(key = rank)
    return {"branches": found[:BRANCHES_MAX], "truncated": len(found) > BRANCHES_MAX}


def _checked_name(repo: Repo, name: str) -> str:
    name = name.strip()
    asked = _run(repo, "check-ref-format", "--branch", name, check = False)
    if name.startswith("-") or asked.code != 0 or asked.text != name or name == "HEAD":
        raise GitRefused("branch_name")
    return name


def _refuse_loose(repo: Repo) -> None:
    if _run(repo, "symbolic-ref", "-q", "HEAD", check = False).code == 0:
        return
    named = ("refs/heads", "refs/remotes", "refs/tags")
    if not _run(repo, "for-each-ref", "--count=1", "--contains=HEAD", *named).text:
        raise GitRefused("loose")


def switch(
    repo: Repo,
    name: str,
    create: bool = False,
    remote: Optional[str] = None,
) -> dict:
    current = operation(repo)
    if current:
        raise GitRefused("operation", current)
    _checkout_ready(repo)
    if remote is not None or not create:
        _refuse_loose(repo)
    if remote is not None:
        if not _REMOTE_NAME.match(remote) or not _ref_exists(repo, f"refs/remotes/{remote}/{name}"):
            raise GitRefused("changed")
        args = ["--create", _checked_name(repo, name), "--track", f"{remote}/{name}"]
    elif create:
        args = ["--create", _checked_name(repo, name)]
    elif _ref_exists(repo, f"refs/heads/{name}"):
        args = ["--no-guess", _checked_name(repo, name)]
    else:
        raise GitRefused("changed")
    _run(
        repo,
        "switch",
        "-q",
        "--no-overwrite-ignore",
        *args,
        timeout = CHECKOUT_SECONDS,
        network = True,
    )
    return {"branch": name}


def _checkouts(repo: Repo) -> dict:
    found, path = {}, ""
    out = _run(repo, "worktree", "list", "--porcelain").out.decode("utf-8", "surrogateescape")
    for line in out.splitlines():
        if line.startswith("worktree "):
            path = line[len("worktree ") :]
        elif line.startswith("branch refs/heads/"):
            found[line[len("branch refs/heads/") :]] = os.path.realpath(path)
    return found


def _main_folder(repo: Repo) -> str:
    if os.path.basename(repo.common) != ".git":
        raise GitRefused("unsupported")
    return os.path.dirname(repo.common)


def add_worktree(repo: Repo, branch: str) -> dict:
    _checkout_ready(repo)
    branch = _checked_name(repo, branch)
    there = _checkouts(repo).get(branch)
    if there and os.path.isdir(there):
        return {"path": there, "created": False, "newBranch": False}
    if there:
        _run(repo, "worktree", "remove", there)
    main = _main_folder(repo)
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", branch).strip(".-")[:60] or "worktree"
    parent = f"{main}-worktrees"
    path = os.path.join(parent, slug)
    number = 2
    while os.path.lexists(path):
        path = os.path.join(parent, f"{slug}-{number}")
        number += 1
    new = not _ref_exists(repo, f"refs/heads/{branch}")
    try:
        os.makedirs(parent, exist_ok = True)
    except OSError as exc:
        raise GitRefused("failed", str(exc)) from exc
    start = "HEAD"
    remote = _push_remote(repo, branch)
    if new and remote and _ref_exists(repo, f"refs/remotes/{remote}/{branch}"):
        start = f"{remote}/{branch}"
    track = "--no-track" if start == "HEAD" else "--track"
    _run(
        repo,
        "worktree",
        "add",
        "-q",
        "--no-checkout",
        *([track, "-b", branch, path, start] if new else [path, branch]),
    )
    try:
        made = open_repo(path)
        _checkout_ready(made)
        _run(made, "reset", "-q", "--hard", timeout = CHECKOUT_SECONDS, network = True)
    except BaseException:
        _run(repo, "worktree", "remove", "--force", path, check = False)
        if new:
            _run(repo, "branch", "-q", "-D", "--", branch, check = False)
        raise
    return {"path": made.root, "created": True, "newBranch": new}


def remove_worktree(repo: Repo, forget_branch: Optional[str] = None) -> None:
    if not repo.linked:
        raise GitRefused("unsupported")
    _refuse_loose(repo)
    main = replace(open_repo(_main_folder(repo)), config = repo.config)
    _run(main, "worktree", "remove", repo.root, timeout = CHECKOUT_SECONDS)
    if forget_branch:
        _run(main, "branch", "-q", "-D", "--", forget_branch, check = False)
    try:
        os.rmdir(os.path.dirname(repo.root))
    except OSError:
        pass


def _reader(root: str) -> Callable[..., bytes]:
    """One request only: the folder can add filters to its config at any time, so ``config`` goes stale."""
    git = shutil.which("git")
    root = os.path.realpath(root)
    if not git or not os.path.lexists(os.path.join(root, ".git")):
        raise GitRefused("unsupported")
    deadline = time.monotonic() + project_files.GIT_TIMEOUT_SECONDS
    try:
        filters = project_files._disabled_filters(git, root, deadline)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        detail = str(exc) if isinstance(exc, project_files.GitUnconfinable) else ""
        raise GitRefused("failed", detail) from exc
    config = ["log.showSignature=false", *filters]

    def read(*args: str, max_bytes: Optional[int] = None) -> bytes:
        deadline = time.monotonic() + project_files.GIT_TIMEOUT_SECONDS
        try:
            return project_files._run_git(
                git, root, [*_worktree_args(root), *args], config, deadline, max_bytes
            )
        except subprocess.CalledProcessError as exc:
            raise GitRefused("changed") from exc
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            raise GitRefused("failed") from exc

    return read


def _refs(read: Callable) -> tuple[dict, dict]:
    out = read(
        "for-each-ref",
        "--format=%(refname)%00%(objectname)%00%(*objectname)%00%(HEAD)%00%(symref)",
        "refs/heads",
        "refs/remotes",
        "refs/tags",
    ).decode("utf-8", "replace")
    labels, targets, heads = {}, {}, set()
    for line in out.split("\n")[:-1]:
        ref, sha, tagged, here, symref = line.split("\0")
        targets[ref] = symref or sha
        _, group, name = ref.split("/", 2)
        if symref:
            continue
        sha = tagged or sha
        kind = {"heads": "branch", "remotes": "remote", "tags": "tag"}[group]
        if group == "heads":
            heads.add((sha, name))
        elif group == "remotes" and (sha, name.partition("/")[2]) in heads:
            continue
        entry = {"kind": "head" if here == "*" else kind, "name": name}
        labels.setdefault(sha, []).insert(0 if here == "*" else len(labels.get(sha, [])), entry)
    return labels, targets


def _compared(read: Callable, targets: dict) -> Optional[dict]:
    main = targets.get("refs/remotes/origin/HEAD")
    for ref in (main, "refs/remotes/origin/main", "refs/remotes/origin/master"):
        if ref in targets:
            counts = read("rev-list", "--left-right", "--count", f"HEAD...{ref}", "--")
            ahead, behind = counts.split()
            name = ref.removeprefix("refs/remotes/")
            return {"base": name, "ahead": int(ahead), "behind": int(behind)}
    return None


def _github(read: Callable) -> Optional[str]:
    for remote in ("upstream", "origin"):
        try:
            url = read("config", "--get", f"remote.{remote}.url").decode("utf-8", "replace")
        except GitRefused:
            continue
        found = _GITHUB.match(_shown_url(url.strip()))
        if found:
            return found[1]
    return None


def _avatar(email: str) -> Optional[str]:
    found = _GITHUB_EMAIL.match(email)
    if not found:
        return None
    if found[1]:
        return f"https://avatars.githubusercontent.com/u/{found[1]}?s=48"
    return f"https://github.com/{found[2]}.png?size=48"


def _born(read: Callable) -> bool:
    try:
        return bool(read("rev-parse", "--verify", "-q", "HEAD"))
    except GitRefused as exc:
        if exc.code != "changed":
            raise
        return False


def log(
    root: str,
    skip: int = 0,
    limit: int = LOG_PAGE,
    query: str = "",
    every: bool = False,
) -> dict:
    read = _reader(root)
    (labels, targets), born, github = _together(
        partial(_refs, read), partial(_born, read), partial(_github, read)
    )
    if not born and not (every and targets):
        return {"commits": [], "more": False, "total": 0, "github": github, "compared": None}
    tips = [*(["HEAD"] if born else []), *(["--branches", "--remotes"] if every else [])]
    fields = "%H%n%P%n%at%n%an%n%ae%n%s"
    query = query.strip().casefold()
    page = (
        [f"--max-count={SEARCH_MAX}"] if query else [f"--skip={skip}", f"--max-count={limit + 1}"]
    )

    def read_page() -> tuple[int, list, bytes]:
        size = int(read("rev-list", "--count", f"--max-count={LOG_SORTED_MAX + 1}", *tips, "--"))
        order = ["--topo-order"] if size <= LOG_SORTED_MAX else []
        return size, order, read("log", "-z", *order, *page, f"--format={fields}", *tips, "--")

    def read_local() -> set:
        if not any(ref.startswith("refs/remotes/") for ref in targets):
            return set()
        unpushed = ("rev-list", "--max-count=1000", *tips, "--not", "--remotes", "--")
        return set(read(*unpushed).decode().split())

    (size, order, out), known, local, compared = _together(
        read_page,
        partial(read, "log", "-z", f"--max-count={FACES_MAX}", "--format=%an%n%ae", *tips, "--"),
        read_local,
        lambda: _compared(read, targets) if born and not skip else None,
    )
    commits = []
    for record in filter(None, out.decode("utf-8", "replace").split("\0")):
        sha, parents, date, author, email, subject = record.split("\n", 5)
        if query and not (sha.startswith(query) or query in f"{subject}\n{author}".casefold()):
            continue
        commits.append((sha, parents.split(), author, email, int(date), subject))
    if query:
        total = len(commits)
        commits = commits[skip : skip + limit + 1]
    else:
        total = size if order and not skip else None
    faces = {}
    for record in filter(None, known.decode("utf-8", "replace").split("\0")):
        name, _, email = record.partition("\n")
        face = _avatar(email)
        if face:
            faces.setdefault(name, face)
    found = []
    for sha, parents, author, email, date, subject in commits[:limit]:
        pull = _PULL.search(subject) if github else None
        found.append(
            {
                "sha": sha,
                "parents": parents,
                "author": author,
                "avatar": _avatar(email) or faces.get(author),
                "date": date,
                "subject": subject,
                "pull": int(pull[1] or pull[2]) if pull else None,
                "refs": labels.get(sha, []),
                "local": sha in local,
            }
        )
    return {
        "commits": found,
        "more": len(commits) > limit,
        "total": total,
        "github": github,
        "compared": compared,
    }


def _commit_range(read: Callable, sha: str) -> tuple[str, str]:
    if not _SHA.match(sha):
        raise GitRefused("changed")
    found = read("rev-list", "--parents", "--max-count=1", sha, "--").decode().split()
    if not found:
        raise GitRefused("changed")
    return (found[1] if len(found) > 1 else _EMPTY_TREES[len(sha)]), found[0]


def commit_changes(root: str, sha: str) -> dict:
    read = _reader(root)
    return _changed_between(read, *_commit_range(read, sha))


def _changed_between(read: Callable, since: str, until: str) -> dict:
    diff = ("diff", *project_files._DIFF_FLAGS, "-M", "-z")
    names, numstat = _together(
        partial(read, *diff, "--name-status", since, until, "--"),
        partial(read, *diff, "--numstat", since, until, "--"),
    )
    counts, _ = project_files._parse_numstat(numstat)
    changes = []
    fields = iter(names.decode("utf-8", "replace").split("\0"))
    for letter in fields:
        if not letter:
            continue
        old = next(fields, "") if letter[0] in "RC" else None
        path = next(fields, "")
        change = {
            "path": path,
            "status": project_files.change_status(f"{letter[0]} ") or "modified",
        }
        if letter[0] == "R" and not _hidden(old):
            change["oldPath"] = old
        elif letter[0] == "R":
            change["status"] = "added"
        if path in counts:
            change["added"], change["removed"] = counts[path]
        if not _hidden(path):
            changes.append(change)
    cap = project_files.CHANGES_MAX
    return {
        "repo": True,
        "branch": None,
        "base": None,
        "changes": changes[:cap],
        "truncated": len(changes) > cap,
    }


def commit_file_diff(root: str, sha: str, path: str) -> dict:
    rel = "/".join(relative_parts(path))
    read = _reader(root)
    since, until = _commit_range(read, sha)
    changes = _changed_between(read, since, until)["changes"]
    change = next((c for c in changes if c["path"] == rel), None)
    if change is None:
        raise ProjectPathError(path)
    old = change.get("oldPath")
    out = read(
        "diff",
        *project_files._DIFF_FLAGS,
        "-M" if old else "--no-renames",
        since,
        until,
        "--",
        *([old] if old else []),
        rel,
        max_bytes = project_files.DIFF_MAX_BYTES,
    )
    text, truncated = project_files._capped_text(out)
    lines = "\n@@ " in text
    return {
        "diff": text if lines else "",
        "binary": not lines and "\nBinary files " in text,
        "truncated": truncated,
    }


def _drafted(root: str, paths: list[str]) -> Iterable[tuple[str, dict]]:
    def diff_of(path: str) -> Optional[dict]:
        try:
            return project_files.git_file_diff(root, path)
        except (ProjectPathError, OSError, subprocess.SubprocessError, ValueError):
            return None

    for start in range(0, len(paths), GIT_AT_ONCE):
        batch = paths[start : start + GIT_AT_ONCE]
        for path, diff in zip(batch, _together(*(partial(diff_of, path) for path in batch))):
            if diff is not None:
                yield path, diff


def draft(root: str, paths: list[str]) -> str:
    parts, left = [], DRAFT_MAX_BYTES
    for path, diff in _drafted(root, paths[:DRAFT_MAX_FILES]):
        body = "\n".join(
            line
            for line in diff["diff"].splitlines()
            if not line.startswith(("diff --git", "index ", "--- ", "+++ "))
        )
        hunk = re.search(r"^@@ -(\S+) \+(\S+)", body, re.MULTILINE)
        kind = "changed"
        if hunk:
            kind = {hunk[1]: "new", hunk[2]: "deleted"}.get("0,0", kind)
        text = f"### {path} ({kind})\n{body or '(no text to show)'}\n".encode()
        share = max(512, left // 2)
        parts.append(text[:share].decode("utf-8", "ignore"))
        left -= min(len(text), share)
        if left <= 512:
            break
    if len(parts) < len(paths):
        parts.append("Other changed files:\n" + "\n".join(paths[len(parts) :][:100]))
    return "\n".join(parts)
