# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import ast
import contextvars
import fnmatch
import functools
import os
import re
import shlex
import sys
import threading
import time
import urllib.parse

# Bound at the bottom of `tools`, not imported: the modules import each other.
_BORROWED = (
    "_ARCHIVE_CTOR_NAMES",
    "_AUTO_SAFE_WRAPPERS",
    "_AUTO_UNSAFE_PY_WRITE_METHODS",
    "_GLOB_META_RE",
    "_MAX_PATH_SCAN_CHARS",
    "_PATH_CTORS",
    "_PATH_PASSTHROUGH_ATTRS",
    "_REDIR_PREFIX_RE",
    "_SANDBOX_SITE_DIR",
    "_WIN_DRIVE_RE",
    "_WRAPPER_VALUE_FLAGS_BY_CMD",
    "_folded_path",
    "_glob_token_sensitive",
    "_has_kwarg_splat",
    "_legacy_sandbox_root",
    "_mode_arg_writes",
    "_parse_python",
    "_posix_join",
    "_references_sensitive_path",
    "_token_command_base",
    "_tree_nodes",
    "current_account_id",
    "sandbox_root",
)


def _bind(namespace) -> None:
    globals().update({name: namespace[name] for name in _BORROWED if name in namespace})
    global _PY_PATH_WRITE_CALLS, _PY_PATH_ARCHIVE_CTORS, _PY_ALIASABLE_PATH_CALLS, _PY_MODE_CALLS
    _PY_PATH_WRITE_CALLS = _PY_PATH_WRITE_CALLS | frozenset(
        namespace.get("_AUTO_UNSAFE_PY_WRITE_METHODS", ())
    )
    _PY_PATH_ARCHIVE_CTORS = _PY_PATH_ARCHIVE_CTORS | frozenset(
        namespace.get("_ARCHIVE_CTOR_NAMES", ())
    )
    _PY_MODE_CALLS |= _PY_PATH_ARCHIVE_CTORS
    _PY_ALIASABLE_PATH_CALLS = (
        frozenset({"open", "fdopen"})
        | _PY_PATH_READ_CALLS
        | _PY_PATH_WRITE_CALLS
        | _PY_PATH_DEST_SECOND_CALLS
        | _PY_PATH_SERIALIZE_CALLS
        | _PY_PATH_CONTENT_FIRST_CALLS
        | _PY_PATH_ARCHIVE_CTORS
        | _PY_PATH_SUBPROCESS_CALLS
    )


_SYSTEM_READ_SILENT_ROOTS = (
    # Credential checks run first, so /etc/shadow still asks despite /etc being here.
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib32",
    "/lib64",
    "/opt",
    "/snap",
    "/nix",
    "/etc",
    "/var/lib",
    "/proc",
    "/sys",
    # Raw disks are left out so they ask; mirrors tool_confinement.
    "/dev/null",
    "/dev/zero",
    "/dev/full",
    "/dev/random",
    "/dev/urandom",
    "/dev/tty",
    "/dev/pts",
    "/dev/stdin",
    "/dev/stdout",
    "/dev/stderr",
    "/dev/nvidiactl",
    "/dev/nvidia-uvm",
    "/dev/nvidia-uvm-tools",
    "/dev/nvidia-modeset",
    "/dev/nvidia-caps",
    *(f"/dev/nvidia{index}" for index in range(64)),
    "/dev/dri",
    "/dev/kfd",
    # Mirrors tool_confinement._SYSTEM_READ_ROOTS; the credential check covers /run/secrets first.
    "/run",
    "/var/run",
    "/System",
    "/Library",
    "/Applications",
    "C:\\Windows",
    "C:\\Program Files",
    "C:\\Program Files (x86)",
    "C:\\ProgramData",
)


# User-owned tmpfs holds user data, not machine state.
_WRITABLE_RUNTIME_SUBTREES = tuple(
    os.path.normcase(part)
    # /dev/fd/<n> reaches whatever the descriptor was opened on, like /proc/self/fd/<n>.
    for part in (
        "/dev/shm",
        "/dev/mqueue",
        "/dev/fd",
        "/run/user",
        "/run/lock",
        "/run/media",
        "/run/mount",
        "/run/host",
    )
)


# A configured root on one of these mounts still covers paths under it.
_USER_STORAGE_MOUNTS = tuple(
    os.path.normcase(part) for part in ("/run/media", "/run/mount", "/run/host")
)


_WRITE_SILENT_DEVICE_NODES = (
    "/dev/null",
    "/dev/zero",
    "/dev/stdout",
    "/dev/stderr",
    "/dev/tty",
    "/dev/full",
)


_SILENT_ROOT_TTL_S = 60.0

# Listing /dev yields node names only, like listing the filesystem root.
_DEV_DIR = os.path.normcase(os.path.normpath("/dev"))


_silent_roots_cache = None


def _normalized_fs_text(text: str) -> str:
    if os.sep != "/":
        text = text.replace("/", os.sep)
    if text[:1] == "~":
        try:
            text = os.path.expanduser(text)
        except Exception:  # noqa: BLE001 - a broken HOME must not break classification
            pass
    return os.path.normcase(os.path.normpath(text)).rstrip(os.sep) or os.sep


def _silent_root_list(producers) -> "tuple[str, ...]":
    roots: "list[str]" = []
    for producer in producers:
        try:
            value = producer()
        except Exception:  # noqa: BLE001 - every root is best effort
            continue
        if value is None:
            continue
        items = value if isinstance(value, (list, tuple, set)) else (value,)
        for item in items:
            if not item:
                continue
            try:
                root = _normalized_fs_text(str(item))
            except Exception:  # noqa: BLE001
                continue
            # "/" would make every path silent, so a root that folds to the filesystem root is dropped.
            if root and root != os.sep and root not in roots:
                roots.append(root)
    return tuple(roots)


def _excluding_ancestors_of_studio_home(roots) -> "tuple[str, ...]":
    """studio.db and auth/ live in the Studio home, so no root may contain it."""
    from utils.paths.storage_roots import studio_root

    try:
        home = _normalized_fs_text(str(studio_root()))
    except Exception:  # noqa: BLE001 - an unresolvable home means nothing to protect against here
        return tuple(roots)
    return tuple(root for root in roots if not (home == root or home.startswith(root + os.sep)))


def _build_silent_roots() -> "tuple[tuple[str, ...], tuple[str, ...]]":
    from utils.paths.storage_roots import (
        cache_root,
        tmp_root,
        well_known_model_dirs,
    )

    # Never the studio home (studio.db, auth/); shared_sandbox_root is that dir by default.
    write_roots = _silent_root_list(
        (
            sandbox_root,
            _legacy_sandbox_root,
            tmp_root,
            # Not the shared bases: they are ancestors of every account's private data.
            _project_silent_roots,
            cache_root,
            lambda: _hf_cache_dirs(),
            lambda: _WRITE_SILENT_DEVICE_NODES,
        )
    )
    write_roots = _excluding_ancestors_of_studio_home(write_roots)
    read_roots = write_roots + _excluding_ancestors_of_studio_home(
        _silent_root_list(
            (
                lambda: _SYSTEM_READ_SILENT_ROOTS,
                lambda: (
                    sys.prefix,
                    sys.base_prefix,
                    sys.exec_prefix,
                    getattr(sys, "base_exec_prefix", ""),
                    os.path.dirname(sys.executable),
                    os.environ.get("VIRTUAL_ENV", ""),
                    _SANDBOX_SITE_DIR,
                ),
                _scan_folder_roots,
                well_known_model_dirs,
                # A write there still asks, so a call cannot plant code it then runs silently.
                _trusted_tool_folder_roots,
            )
        )
    )
    return read_roots, write_roots


def _project_silent_roots() -> "tuple[str, ...]":
    """A saved projects home grants no access to its other contents."""
    from utils.account_context import is_owner_context
    from utils.paths.storage_roots import documents_root, project_workspaces_root

    if not is_owner_context():
        return (str(project_workspaces_root()),)
    override = (os.environ.get("UNSLOTH_STUDIO_PROJECTS_HOME") or "").strip()
    roots = [
        os.path.expanduser(override)
        if override
        else str(documents_root() / "Unsloth Studio" / "Projects")
    ]
    if not _studio_db_exists():
        return tuple(roots)
    from storage.studio_db import list_chat_project_root_paths
    from utils.project_workspace_settings import owner_project_workspaces_roots

    homes = tuple(
        _normalized_fs_text(os.path.realpath(home)) for home in owner_project_workspaces_roots()
    )
    for root in list_chat_project_root_paths():
        path = _normalized_fs_text(os.path.realpath(root))
        if any(path.startswith(home.rstrip(os.sep) + os.sep) and path != home for home in homes):
            roots.append(path)
    return tuple(roots)


def _chosen_folder_roots() -> "tuple[str, ...]":
    from core.inference.tools import classified_user_folder
    try:
        return _excluding_ancestors_of_studio_home(_silent_root_list((classified_user_folder,)))
    except Exception:  # noqa: BLE001 - fails closed: the call asks
        return ()


def _hf_cache_dirs() -> "tuple[str, ...]":
    """Without studio.db the configured value is skipped, since reading it would create the file."""
    from utils.hf_cache_settings import known_hf_cache_homes, known_hf_hub_caches

    if not _studio_db_exists():
        from utils.hf_cache_settings import get_hf_cache_paths
        try:
            paths = get_hf_cache_paths()
        except Exception:  # noqa: BLE001 - best effort, as every root here is
            return ()
        return tuple(str(p) for p in (paths.cache_home, paths.hub_cache, paths.xet_cache) if p)
    return tuple(str(p) for p in (*known_hf_cache_homes(), *known_hf_hub_caches()))


_studio_db_path_cache: "tuple | None" = None


def _studio_db_path_for(identity) -> "str | None":
    global _studio_db_path_cache
    cached = _studio_db_path_cache
    if cached is not None and cached[0] == identity:
        return cached[1]
    from storage.studio_db import studio_db_path

    try:
        path = str(studio_db_path())
    except Exception:  # noqa: BLE001 - an unresolvable path is no database
        path = None
    _studio_db_path_cache = (identity, path)
    return path


def _studio_db_revision(identity = ()) -> int:
    """Committed changes land in studio.db-wal and leave the main file's mtime alone."""
    path = _studio_db_path_for(identity)
    if path is None:
        return 0
    try:
        revision = os.stat(path).st_mtime_ns
    except Exception:  # noqa: BLE001 - no database is a stable revision of its own
        return 0
    try:
        wal = os.stat(f"{path}-wal")
        # A commit within the mtime granularity still grows the log.
        revision ^= wal.st_mtime_ns ^ wal.st_size
    except Exception:  # noqa: BLE001 - no WAL is simply no extra revision
        pass
    return revision


def _studio_db_exists() -> bool:
    from storage.studio_db import studio_db_path
    try:
        return studio_db_path().exists()
    except Exception:  # noqa: BLE001 - an unresolvable path is no stored setting either
        return False


def _scan_folder_roots() -> "tuple[str, ...]":
    from storage.studio_db import list_scan_folders
    if not _studio_db_exists():
        return ()
    return tuple(str(row.get("path") or "") for row in list_scan_folders())


def _trusted_tool_folder_roots() -> "tuple[str, ...]":
    if not _studio_db_exists():
        return ()
    from . import os_sandbox

    _trusted_roots_built.roots = os_sandbox.trusted_tool_folder_roots()
    return _trusted_roots_built.roots


# Trusted roots of this thread's allowlist build; per thread so a concurrent build can't overwrite them.
_trusted_roots_built = threading.local()


def _trusted_roots_moved(roots) -> bool:
    return any(os.path.realpath(root) != root for root in roots)


# Every env var that relocates a root must be listed, or old roots stay live until the TTL.
_SILENT_ROOT_ENV_KEYS = (
    "UNSLOTH_STUDIO_HOME",
    "STUDIO_HOME",
    "UNSLOTH_STUDIO_PROJECTS_HOME",
    "UNSLOTH_STUDIO_DOCUMENTS_HOME",
    "OLLAMA_MODELS",
    "UNSLOTH_STUDIO_SANDBOX_HOME",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "XDG_CACHE_HOME",
    "VIRTUAL_ENV",
)


def forget_silent_roots() -> None:
    global _silent_roots_cache
    _silent_roots_cache = None


def _silent_roots() -> "tuple[tuple[str, ...], tuple[str, ...]]":
    global _silent_roots_cache
    try:
        account = current_account_id() or ""
        from utils.account_context import via_api_key_context
        api_key = via_api_key_context()
    except Exception:  # noqa: BLE001
        account, api_key = "", True
    from core.inference.skills import current_project_skills

    environment = tuple(os.environ.get(k) for k in _SILENT_ROOT_ENV_KEYS)
    identity = (account, api_key, current_project_skills(), environment)
    account = identity + (_studio_db_revision(identity),)
    now = time.monotonic()
    cached = _silent_roots_cache
    if (
        cached is not None
        and cached[1] == account
        and now - cached[0] < _SILENT_ROOT_TTL_S
        and not _trusted_roots_moved(cached[4])
    ):
        return cached[2], cached[3]
    _trusted_roots_built.roots = ()
    try:
        read_roots, write_roots = _build_silent_roots()
    except Exception:  # noqa: BLE001 - no allowlist is the fail-closed direction (more prompts)
        read_roots, write_roots = (), ()
    _silent_roots_cache = (now, account, read_roots, write_roots, _trusted_roots_built.roots)
    return read_roots, write_roots


def _looks_absolute(text: str) -> bool:
    """Windows spellings count on every OS: a false match only prompts."""
    if not text:
        return False
    if text[0] == "/":
        return True
    if text[:5].lower() == "file:":
        uri_path = _file_uri_path(text)
        return bool(uri_path) and _looks_absolute(uri_path)
    if text[0] == "~":
        # A plain `~` is the sandbox, since the child's HOME is the workdir.
        return not (len(text) == 1 or text[1] in "/\\")
    # A leading backslash is root-relative on Windows, not sandbox-relative.
    if text[0] == "\\":
        return True
    # `C:notes.txt` resolves against drive C's current directory, not the session workdir.
    return bool(_WIN_DRIVE_RE.match(text) or _WIN_DRIVE_RELATIVE_RE.match(text))


# Anchored and single-colon so `${p:0:3}` is not read as a path on drive P.
_WIN_DRIVE_RELATIVE_RE = re.compile(r"^[A-Za-z]:(?![\\/:])[^:\s]+$")


_PROC_ID_RE = r"(?:self|thread-self|\d+|\$\$|\$\{?BASHPID\}?|\$\{?PPID\}?)"
_PROC_MAGIC_LINK_RE = re.compile(
    rf"/proc/{_PROC_ID_RE}/(?:task/{_PROC_ID_RE}/)?(?:root|cwd|fd)(?:/|$)"
)


_FILE_URI_RE = re.compile(r"^file://(?:localhost)?(?=/)|^file:(?=/)", re.IGNORECASE)


def _contained_in(candidate: str, roots) -> bool:
    return any(candidate == root or candidate.startswith(root + os.sep) for root in roots)


def _uncovered_runtime_subtree(path: str, roots) -> bool:
    return _contained_in(path, _WRITABLE_RUNTIME_SUBTREES) and not _contained_in(
        path, tuple(root for root in roots if _contained_in(root, _USER_STORAGE_MOUNTS))
    )


def _follows_its_own_root_link(candidate: str, resolved: str, roots) -> bool:
    for root in roots:
        if not _contained_in(candidate, (root,)):
            continue
        target = _resolved_fs_text(root)
        if (
            target != root
            and _contained_in(target, _WRITABLE_RUNTIME_SUBTREES)
            and _contained_in(resolved, (target,))
        ):
            return True
    return False


def _resolved_fs_text(text: str) -> str:
    try:
        return _normalized_fs_text(os.path.realpath(text))
    except Exception:  # noqa: BLE001 - an unresolvable path keeps the lexical answer
        return text


def _file_uri_path(text: str) -> "str | None":
    if not _FILE_URI_RE.match(text):
        return None
    path = _FILE_URI_RE.sub("", text, count = 1)
    for separator in ("?", "#"):
        cut = path.find(separator)
        if cut != -1:
            path = path[:cut]
    if "%" in path:
        try:
            path = urllib.parse.unquote(path)
        except Exception:  # noqa: BLE001 - a malformed escape must not break classification
            pass
    return path or None


def _names_a_managed_account_subtree(candidate: str) -> bool:
    parts = candidate.replace("\\", "/").lower().split("/")
    return any(part == "accounts" and index + 1 < len(parts) for index, part in enumerate(parts))


def _path_needs_approval(text, *, writing: bool = False) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    text = text.strip()
    if len(text) > _MAX_PATH_SCAN_CHARS:
        return True
    # \x02 marks a pathlib .parent that escapes its root.
    if "\x02" in text:
        return True
    # \x00 marks a segment the folder could not resolve.
    if "\x00" in text:
        return False
    uri_path = _file_uri_path(text)
    if uri_path is not None:
        return _path_needs_approval(uri_path, writing = writing)
    if not _looks_absolute(text):
        return bool(_references_sensitive_path(text) or _glob_token_sensitive(text))
    try:
        candidate = _normalized_fs_text(text)
    except Exception:  # noqa: BLE001
        return True
    # No silent root covers the filesystem root itself; listing it only yields names.
    if not writing and candidate in (os.sep, _DEV_DIR):
        return False
    # Kernel magic symlinks: `/proc/self/root/home/x` opens `/home/x` while looking like /proc.
    if _PROC_MAGIC_LINK_RE.match(candidate.replace(os.sep, "/")):
        return True
    # /run/user and /dev/shm hold user data; checked first so the enclosing root cannot cover them.
    read_roots, write_roots = _silent_roots()
    roots = write_roots if writing else read_roots
    if _uncovered_runtime_subtree(candidate, roots) or not _contained_in(candidate, roots):
        # Relative paths in the project's chosen folder run silently, so its full paths do too.
        roots = roots + _chosen_folder_roots()
        if _uncovered_runtime_subtree(candidate, roots) or not _contained_in(candidate, roots):
            return True
    # Shared project and tmp bases hold every account's subtree; never silent.
    if _names_a_managed_account_subtree(candidate):
        return True
    # Symlinks may escape a silent root; the race after this check is the sandbox's job.
    resolved = _resolved_fs_text(candidate)
    if resolved != candidate:
        lexical_roots = roots
        # A root may itself be a symlink (a sandbox under macOS `/tmp`), so resolved roots count too.
        if not _contained_in(resolved, roots) or _contained_in(
            resolved, _WRITABLE_RUNTIME_SUBTREES
        ):
            roots = roots + tuple(_resolved_fs_text(r) for r in roots)
        if not _contained_in(resolved, roots):
            return True
        # A link into /run/user must ask, unless it follows its own root link (macOS `/dev/stdout` -> `/dev/fd/1`).
        if _uncovered_runtime_subtree(resolved, roots) and not _follows_its_own_root_link(
            candidate, resolved, lexical_roots
        ):
            return True
        if _names_a_managed_account_subtree(resolved):
            return True
    # The resolved target too: /models/public -> $HF_HOME/token.
    if _credential_under_silent_root(candidate) or (
        resolved != candidate and _credential_under_silent_root(resolved)
    ):
        return True
    if resolved != candidate and _references_sensitive_path(resolved):
        return True
    return bool(_references_sensitive_path(text) or _glob_token_sensitive(text))


# Name-based so a relocated cache (HF_HOME=/media/hf-cache) still hides its token store.
_CREDENTIAL_BASENAMES = frozenset(
    {
        "token",
        "stored_tokens",
        "credentials",
        "auth.db",
        ".netrc",
        "netrc",
        ".git-credentials",
        ".pypirc",
        ".npmrc",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
    }
)


_CREDENTIAL_PATH_SUFFIXES = (
    "/etc/gshadow",
    "/etc/gshadow-",
    "/etc/krb5.keytab",
    "/etc/master.passwd",
    "/etc/security/opasswd",
    "/etc/ipsec.secrets",
)


def _credential_under_silent_root(candidate: str) -> bool:
    if os.path.basename(candidate) in _CREDENTIAL_BASENAMES:
        return True
    unified = candidate.replace("\\", "/")
    if any(unified.endswith(suffix) for suffix in _CREDENTIAL_PATH_SUFFIXES):
        return True
    return "/auth/" in unified + "/"


# cd re-points later relative operands, so it counts as a read; `cd /usr/lib && ls` stays silent.
_PATH_READ_COMMANDS = frozenset(
    """
    cat zcat bzcat xzcat lzcat lz4cat zstdcat iconv test [ [[ tac head tail less more wc stat
    file od xxd hexdump strings base64 b64encode md5 md5sum sha1sum sha224sum sha256sum
    sha384sum sha512sum shasum cksum sum cut sort uniq nl rev column paste join comm expand
    unexpand fold fmt jq yq diff cmp grep egrep fgrep rg ag ack ls dir du tree find fd readlink
    realpath awk gawk mawk sed openssl xmllint csvlook type get-content gc tar 7z unrar cd pushd
    """.split()
)


_PATH_WRITE_COMMANDS = frozenset(
    {
        "chmod",
        "chown",
        "chgrp",
        "tee",
        "touch",
        "mkdir",
        "truncate",
        "shred",
        "zip",
        "gzip",
        "gunzip",
        "bzip2",
        "bunzip2",
        "xz",
        "unxz",
        "zstd",
    }
)
_STDOUT_COMPRESSORS = frozenset({"gzip", "gunzip", "bzip2", "bunzip2", "xz", "unxz", "zstd"})
_STDOUT_FLAGS = frozenset({"-c", "--stdout", "--to-stdout"})


_PATH_DEST_LAST_COMMANDS = frozenset({"cp", "mv", "install", "ln", "rsync"})


_PATH_DEST_FIRST_COMMANDS = frozenset({"zip"})


# `mv` removes its source, and `ln` gives the sandbox a name that writes to it.
_PATH_SOURCE_MUTATING_COMMANDS = frozenset({"mv", "ln"})


# awk and jq are absent because their first positional is a program.
_PATH_SCRIPT_COMMANDS = frozenset(
    """
    python python2 python3 py perl bash sh zsh ksh dash fish csh tcsh source ruby node deno bun
    php lua luajit julia rscript duckdb curl wget date unzip
    """.split()
)


_PATH_FLAG_ONLY_COMMANDS = frozenset("git make jq gcc g++ cc c++ clang clang++".split())


# Number of leading positionals that are a program, pattern or mode, not a file.
_PATH_ARG_SKIP = {
    "chmod": 1,
    "chown": 1,
    "chgrp": 1,
    "sed": 1,
    "awk": 1,
    "gawk": 1,
    "mawk": 1,
    "jq": 1,
    "yq": 1,
    "grep": 1,
    "egrep": 1,
    "fgrep": 1,
    "rg": 1,
    "ag": 1,
    "ack": 1,
    "tar": 1,
    "openssl": 1,
    "xargs": 1,
}


_PATH_SKIP_FIRST_ARG_ONLY = frozenset({"tar"})


_ARCHIVE_CREATE_LONG_FLAGS = frozenset(
    {"--create", "--append", "--update", "--delete", "--concatenate", "--catenate"}
)


_ARCHIVE_WRITE_SHORT_MODES = ("c", "r", "u", "A")
_SEVENZIP_WRITE_COMMANDS = frozenset({"a", "u", "d", "rn"})


_PATTERN_SUPPLYING_FLAGS = {
    "grep": {"-f", "--file", "-e", "--regexp"},
    "egrep": {"-f", "--file", "-e", "--regexp"},
    "fgrep": {"-f", "--file", "-e", "--regexp"},
    "rg": {"-f", "--file", "-e", "--regexp", "--files"},
    "ag": {"-f", "--file", "-e"},
    "ack": {"-f", "--file"},
    "sed": {"-f", "--file", "-e", "--expression"},
    "awk": {"-f", "--file"},
    "gawk": {"-f", "--file"},
    "mawk": {"-f", "--file"},
}


# These `open()` functions take the path first, unlike `Path(p).open()`.
_PY_MODULE_OPEN_RECEIVERS = frozenset(
    """
    io os posix gzip bz2 lzma codecs tokenize dbm shelve wave tarfile builtins __builtin__ PIL
    Image fitz pymupdf pdfplumber pikepdf Pdf av
    """.split()
)


# Module receivers put paths in the arguments: `os.rename(src, dst)` vs `Path(src).rename(dst)`.
_PY_MODULE_PATH_RECEIVERS = _PY_MODULE_OPEN_RECEIVERS | frozenset(
    {
        "shutil",
        "pathlib",
        "zipfile",
        "json",
        "pickle",
        "numpy",
        "np",
        "torch",
        "joblib",
        "cv2",
        "pandas",
        "pd",
    }
)


# `test`/`[` touch the filesystem only through file operators; other operands are strings.
_TEST_COMMANDS = frozenset({"test", "[", "[["})
_TEST_FILE_UNARY_FLAGS = frozenset(
    """
    -a -b -c -d -e -f -g -h -k -p -r -s -u -w -x -G -L -N -O -S
    """.split()
)
_TEST_FILE_BINARY_OPS = frozenset({"-nt", "-ot", "-ef"})


def _test_command_operands(args) -> "list[str]":
    paths: "list[str]" = []
    for index, arg in enumerate(args):
        if arg in _TEST_FILE_UNARY_FLAGS:
            if index + 1 < len(args):
                paths.append(args[index + 1])
        elif arg in _TEST_FILE_BINARY_OPS:
            if index:
                paths.append(args[index - 1])
            if index + 1 < len(args):
                paths.append(args[index + 1])
    return paths


_PATH_FORWARDING_COMMANDS = frozenset({"xargs", "parallel"})


_NEVER_RE = re.compile(r"(?!)")
_NAME_LISTERS = {
    **dict.fromkeys(
        ("find", "bfs"), re.compile(r"-(?:exec(?:dir)?|ok(?:dir)?|delete|fprint[0f]?|fls)")
    ),
    **dict.fromkeys(("fd", "fdfind"), re.compile(r"-\w*[xX]|--exec(?:-batch)?(?:=.*)?")),
    **dict.fromkeys(("locate", "plocate", "ls", "dir", "du"), _NEVER_RE),
    "tree": re.compile(r"-o.*"),
}
_TREE_SWITCHES = {
    **dict.fromkeys("find bfs fd fdfind locate plocate tree rg ag ack tar 7z 7za 7zr".split()),
    **dict.fromkeys(
        ("grep", "egrep", "fgrep"),
        re.compile(r"-\w*[rR]\w*|--(?:dereference-)?recursive|(?:--directories=)?recurse"),
    ),
    **dict.fromkeys(("ls", "dir"), re.compile(r"-\w*R\w*|--recursive")),
    "du": re.compile(r"-\w*a\w*|--all"),
    "cp": re.compile(r"-\w*[rRa]\w*|--recursive|--archive"),
    "rsync": re.compile(r"-\w*[ra]\w*|--recursive|--archive"),
    "diff": re.compile(r"-\w*r\w*|--recursive"),
    "zip": re.compile(r"-\w*r\w*|--recurse-paths"),
}
_NAME_FILTERS = frozenset("head tail wc sort uniq grep egrep fgrep cut tr cat nl".split())
_OPENS_LISTED_RE = re.compile(r"--f(?!ie)|--comp")
_SHELLS = frozenset("bash sh zsh dash ksh".split())


def _opens_listed_files(tokens, index = 0) -> bool:
    if index >= len(tokens):
        return True
    command = _token_command_base(tokens[index])
    if command in ("sort", "wc"):
        for pos in range(index + 1, len(tokens)):
            if not tokens[pos].strip(";&|()"):
                break
            if _OPENS_LISTED_RE.match(tokens[pos]):
                return True
    return command not in _NAME_FILTERS


def _saves_output(tokens, index: int) -> bool:
    prefix = _REDIR_PREFIX_RE.match(tokens[index])
    if not prefix or ">" not in tokens[index] or tokens[index][0] in "023456789":
        return False
    target = tokens[index][prefix.end() :] or "".join(tokens[index + 1 : index + 2])
    return not target.startswith(("/dev/null", "&"))


def _shell_signs(tokens, index: int) -> "list[str]":
    if not tokens[index].strip(";&|()"):
        return re.findall(r"&&|\|\||[|;()]", tokens[index])
    starts = not index or _looks_separator_for_paths(tokens[index - 1])
    return [tokens[index]] if starts else []


def _group_ends(tokens) -> "list[int]":
    ends = [len(tokens)] * len(tokens)
    groups: list = [("", [])]
    for index in range(len(tokens)):
        for sign in _shell_signs(tokens, index):
            opener = groups[-1][0]
            if sign == "(" or sign in _SHELL_GROUP_OPENERS:
                groups.append((sign, []))
            elif opener and (sign == ")" if opener == "(" else sign in _SHELL_GROUP_CLOSERS):
                for inside in groups.pop()[1]:
                    ends[inside] = index
        groups[-1][1].append(index)
    return ends


def _names_go_on(tokens, index: int, ends) -> bool:
    depth, follows = 0, True
    while index < len(tokens):
        if depth == 0 and _saves_output(tokens, index):
            return True
        for sign in _shell_signs(tokens, index):
            if sign == "(" or sign in _SHELL_GROUP_OPENERS:
                depth += 1
            elif sign == ")" or sign in _SHELL_GROUP_CLOSERS:
                follows = follows or depth == 0
                depth = max(0, depth - 1)
            elif depth == 0 and sign in (";", "&&", "||"):
                follows = False
            elif depth == 0 and follows and sign == "|":
                if _opens_listed_files(tokens, index + 1):
                    return True
        index = index + 1 if follows or depth else ends[index]
    return False


def _listing_actions(command: str, args):
    if command == "rg" and "--files" in args:
        return _NAME_LISTERS["fd"]
    return _NAME_LISTERS.get(command)


def _reads_whole_tree(command: str, args, names_go_on) -> bool:
    if command not in _TREE_SWITCHES:
        return False
    switches = _TREE_SWITCHES[command]
    if switches and not any(map(switches.fullmatch, args)):
        return False
    acts = _listing_actions(command, args)
    return acts is None or any(map(acts.fullmatch, args)) or names_go_on()


def _is_filesystem_root(path: str) -> bool:
    return path[:1] in ("/", os.sep) and not os.path.normpath(path).strip("/\\")


def _below_root(arg: str) -> str:
    first = arg.split("/", 1)[0]
    if not first or first[0] == "-" or _looks_absolute(arg):
        return arg
    found = first == "." or _GLOB_META_RE.search(first) or os.path.lexists("/" + first)
    # Git Bash has the drives there: `c/Users`.
    drive = os.sep != "/" and arg[1:2] == "/"
    return "/" + arg if found or drive else arg


@functools.lru_cache(maxsize = 1)
def _classified_terminal_commands() -> frozenset:
    return frozenset(
        _PATH_READ_COMMANDS
        | _PATH_WRITE_COMMANDS
        | _PATH_DEST_LAST_COMMANDS
        | _PATH_SCRIPT_COMMANDS
        | _PATH_FLAG_ONLY_COMMANDS
        | _PATH_ARCHIVE_COMMANDS
        | _PATH_FORWARDING_COMMANDS
        | frozenset(_PATH_FLAG_SPECS)
        | frozenset(_tools._AUTO_SAFE_TERMINAL_COMMANDS)
    )


# An unlisted flag does not consume the next token, so its path still counts as a positional.
_PATH_FLAG_SPECS = {
    "cp": {"-t": "write", "--target-directory": "write", "-S": "skip", "--suffix": "skip"},
    "mv": {"-t": "write", "--target-directory": "write", "-S": "skip", "--suffix": "skip"},
    "iconv": {
        "-o": "write",
        "--output": "write",
        "-f": "skip",
        "--from-code": "skip",
        "-t": "skip",
        "--to-code": "skip",
    },
    "make": {
        "-f": "read",
        "--file": "read",
        "--makefile": "read",
        # `-C DIR` is where recipes run and write.
        "-C": "write",
        "--directory": "write",
        "-j": "skip",
        "--jobs": "skip",
        "-l": "skip",
    },
    "gcc": {"-o": "write"},
    "g++": {"-o": "write"},
    "cc": {"-o": "write"},
    "c++": {"-o": "write"},
    "clang": {"-o": "write"},
    "clang++": {"-o": "write"},
    "install": {
        "-t": "write",
        "--target-directory": "write",
        "-m": "skip",
        "-g": "skip",
        "-o": "skip",
    },
    "ln": {"-t": "write", "--target-directory": "write", "-S": "skip", "--suffix": "skip"},
    "rsync": {"--exclude": "skip", "--exclude-from": "read", "--files-from": "read"},
    "sort": {
        "-o": "write",
        "--output": "write",
        "--files0-from": "read",
        "--random-source": "read",
        "-t": "skip",
        "--field-separator": "skip",
        "-k": "skip",
        "--key": "skip",
        "-T": "skip",
        "--temporary-directory": "skip",
        "-S": "skip",
        "--buffer-size": "skip",
    },
    "grep": {
        "-f": "read",
        "--file": "read",
        "--exclude-from": "read",
        "-e": "skip",
        "--regexp": "skip",
        "--include": "skip",
        "--exclude": "skip",
        "--exclude-dir": "skip",
        "-m": "skip",
        "-A": "skip",
        "-B": "skip",
        "-C": "skip",
        "-d": "skip",
        "-D": "skip",
    },
    "tar": {
        "-f": "archive",
        "--file": "archive",
        "-g": "write",
        "--listed-incremental": "write",
        "-C": "extract_dir",
        "--directory": "extract_dir",
        "-T": "read",
        "--files-from": "read",
        "--add-file": "read",
        "-X": "read",
        "--exclude-from": "read",
        "--exclude": "skip",
    },
    "diff": {
        "--from-file": "read",
        "--to-file": "read",
        "-X": "read",
        "--exclude-from": "read",
        "-S": "read",
        "--starting-file": "read",
        "-x": "skip",
        "--exclude": "skip",
        "-D": "skip",
        "--ifdef": "skip",
        "--label": "skip",
        "-W": "skip",
        "--width": "skip",
        "--tabsize": "skip",
        "--horizon-lines": "skip",
        "--line-format": "skip",
        "-C": "skip",
        "--context": "skip",
        "-U": "skip",
        "--unified": "skip",
    },
    # A read in the `-C` dir has no operand, so only this flag spec catches it.
    "git": {
        "-C": "read",
        "--git-dir": "read",
        "--work-tree": "read",
        "--add-file": "read",
        "--output": "write",
        "-o": "write",
        "--separate-git-dir": "write",
        "-c": "skip",
        "--exec-path": "skip",
        "--namespace": "skip",
    },
    "curl": {
        "-K": "read",
        "--config": "read",
        "-o": "write",
        "--output": "write",
        # `-O` contributes no operand, so the download dir is the only signal.
        "--output-dir": "write",
        "-O": "skip",
        "-d": "skip",
        "--data": "skip",
        "-H": "skip",
        "--header": "skip",
        "-X": "skip",
        "--request": "skip",
        "-u": "skip",
        "--user": "skip",
        "-A": "skip",
        "--user-agent": "skip",
        "-e": "skip",
        "--referer": "skip",
        "--max-time": "skip",
        "--connect-timeout": "skip",
    },
    "wget": {
        "-O": "write",
        "--output-document": "write",
        "-P": "write",
        "--directory-prefix": "write",
        "-o": "write",
        "--output-file": "write",
        "-a": "write",
        "--append-output": "write",
        "--header": "skip",
    },
    "zip": {"-x": "skip", "-i": "skip"},
    # unzip -l asks too, since every unzip operand is checked as a write.
    "unzip": {"-d": "write", "-x": "skip", "-O": "skip", "-P": "skip"},
    "cut": {
        "-d": "skip",
        "--delimiter": "skip",
        "-f": "skip",
        "--fields": "skip",
        "-c": "skip",
        "--characters": "skip",
        "-b": "skip",
        "--bytes": "skip",
        "--output-delimiter": "skip",
    },
    "awk": {"-f": "read", "--file": "read", "-v": "skip", "--assign": "skip", "-F": "skip"},
    "sed": {"-f": "read", "--file": "read", "-e": "skip", "--expression": "skip", "-l": "skip"},
    "jq": {
        "-f": "read",
        "--from-file": "read",
        "-L": "read",
        "--library-path": "read",
        "--arg": "skip",
        "--argjson": "skip",
        "--indent": "skip",
    },
    "find": {
        "-name": "skip",
        "-iname": "skip",
        "-path": "skip",
        "-regex": "skip",
        "-newer": "read",
    },
    "fd": {
        "--base-directory": "read",
        "--search-path": "read",
        "--ignore-file": "read",
        "--exclude": "skip",
    },
    "column": {"-s": "skip", "--separator": "skip", "-o": "skip", "--output-separator": "skip"},
    "paste": {"-d": "skip", "--delimiters": "skip"},
    "join": {"-t": "skip", "-1": "skip", "-2": "skip", "-e": "skip", "-o": "skip"},
    "head": {"-n": "skip", "--lines": "skip", "-c": "skip", "--bytes": "skip"},
    "tail": {"-n": "skip", "--lines": "skip", "-c": "skip", "--bytes": "skip"},
    "openssl": {"-in": "read", "-out": "write"},
    "du": {"--exclude": "skip"},
    "date": {
        "-f": "read",
        "--file": "read",
        "-r": "read",
        "--reference": "read",
        "-d": "skip",
        "--date": "skip",
        "-s": "skip",
    },
    "tree": {"-o": "write", "-P": "skip", "-I": "skip"},
    "cd": {},
}


_RG_EXTRA_FLAG_SPEC = {
    "--ignore-file": "read",
    "--pre": "skip",
    "--type-add": "skip",
    "--colors": "skip",
}


for _alias, _base in (
    ("egrep", "grep"),
    ("fgrep", "grep"),
    ("rg", "grep"),
    ("ag", "grep"),
    ("ack", "grep"),
    ("gawk", "awk"),
    ("mawk", "awk"),
    ("yq", "jq"),
    ("7z", "zip"),
    ("pushd", "cd"),
):
    _PATH_FLAG_SPECS[_alias] = _PATH_FLAG_SPECS[_base]
_PATH_FLAG_SPECS["rg"] = {**_PATH_FLAG_SPECS["rg"], **_RG_EXTRA_FLAG_SPEC}

_PATH_ARCHIVE_COMMANDS = frozenset({"tar", "zip", "7z"})


_WRAPPER_VALUE_FLAGS = frozenset(
    {"-n", "-u", "--unset", "-S", "--signal", "-k", "--kill-after", "--chdir", "-C"}
)


# Wrappers whose first bare operand belongs to the wrapper (`timeout 5 cat x`).
_WRAPPER_LEADING_VALUE_COMMANDS = frozenset({"timeout", "nice", "ionice", "stdbuf"})


_WRAPPER_LEADING_DURATION_RE = re.compile(r"^\d+(?:\.\d+)?[smhd]?$")


_PATH_HINT_RE = re.compile(r"[/~\\:]|\bp?locate\b")


_SED_INPLACE_FLAGS = ("-i", "--in-place")
# These take the rest of the token as a value, so `perl -Ilib` is not an `-i`.
_SHORT_OPTION_VALUE_CHARS = "eflI"


def _clusters_inplace(arg: str) -> bool:
    if not arg.startswith("-") or arg.startswith("--"):
        return False
    for char in arg[1:]:
        if char == "i":
            return True
        if char in _SHORT_OPTION_VALUE_CHARS:
            break
    return False


_REDIR_WRITE_RE = re.compile(r"^\d*(?:>>?\|?|&>>?)$")


# `<<` and `<<<` take a delimiter or literal data, never a file.
_REDIR_READ_RE = re.compile(r"^\d*<$")


_REDIR_HEREDOC_RE = re.compile(r"^\d*<<<?-?$")


_SHELL_ASSIGN_TOKEN_RE = re.compile(r"^[A-Za-z_]\w*=")


# A switch such as `cmd /c`, not a path; a dot keeps `/recording.wav` a file.
_BARE_SWITCH_RE = re.compile(r"^[/\\][^/\\.]*$")


_OUTPUT_FILE_FLAGS = frozenset({"-o", "--output"})

_COMMAND_OUTPUT_FLAGS = {"pandoc": frozenset({"--extract-media", "--log"})}
_MAGICK_OUTPUT_FLAGS = frozenset({"-write", "+write"})

# ffmpeg's tee muxer: `[f=mp4]/out/a.mp4|b.mkv`.
_FFMPEG_TEE_OPTIONS_RE = re.compile(r"^\[[^\]]*\]")

# ffmpeg's file-writing options are too many to list, so any operand no read flag takes is an output.
_POSITIONAL_OUTPUT_COMMANDS = {
    "ffmpeg": "not_option_value",
    "magick": "last",
    "convert": "last",
    "composite": "last",
    "montage": "last",
    "mogrify": "all",
    "compare": "third_image",
}
_MAGICK_VERB_OUTPUTS = {
    "identify": None,
    "display": None,
    "animate": None,
    "compare": "third_image",
    "mogrify": "all",
}

# Unlisted flags count as valueless, so a missed valued flag can only add a prompt.
_MAGICK_COMPARE_VALUE_FLAGS = dict.fromkeys(
    "-alpha -authenticate -background -channel -colorspace -compose -compress -debug -decipher "
    "-define -density -depth -dissimilarity-threshold -encipher -extract -format -fuzz -gravity "
    "-highlight-color -interlace -log -lowlight-color -metric -precision -quality -read-mask "
    "-sampling-factor -seed -similarity-threshold -size -type -virtual-pixel -write-mask".split(),
    1,
) | {"-limit": 2, "-set": 2}

_FFMPEG_READ_VALUE_FLAGS = frozenset(
    "-i -filter_script -filter_complex_script -attach -fpre -vpre -apre -spre -pre "
    "-hls_key_info_file".split()
)

_MAGICK_COMMANDS = frozenset(
    "magick convert composite montage mogrify compare display animate identify".split()
)
# `png:/out.png`
_MAGICK_CODER_PREFIX_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]+:(?=[/\\~]|[A-Za-z]:)")


def _segment_runs_magick(segment) -> bool:
    command = next((t for t in segment if not _SHELL_ASSIGN_TOKEN_RE.match(t)), "")
    return _tools._token_command_base(command) in _MAGICK_COMMANDS


def _magick_images(args) -> "list[str]":
    images, skip = [], 0
    for arg in args:
        if arg in ("(", ")"):
            continue
        if skip:
            skip -= 1
        elif len(arg) > 1 and arg[0] in "-+":
            skip = _MAGICK_COMPARE_VALUE_FLAGS.get(arg, 0) if arg[0] == "-" else 0
        else:
            images.append(arg)
    return images


def _unlisted_command_operands(command, args) -> "list[tuple[str, bool]]":
    outputs = _POSITIONAL_OUTPUT_COMMANDS.get(command)
    if command == "magick" and args and args[0] in _MAGICK_VERB_OUTPUTS:
        outputs = _MAGICK_VERB_OUTPUTS[args[0]]
    images = _magick_images(args[1:] if command == "magick" else args)
    output_flags = _OUTPUT_FILE_FLAGS | _COMMAND_OUTPUT_FLAGS.get(command, frozenset())
    if command in _MAGICK_COMMANDS:
        output_flags |= _MAGICK_OUTPUT_FLAGS
    operands = []
    writes_next = False
    for index, arg in enumerate(args):
        writing, writes_next = writes_next, False
        value = arg
        if arg in output_flags or arg.split(":")[0] in output_flags:
            writes_next = True
            continue
        if arg.startswith("-"):
            flag, _, value = arg.partition("=")
            if not value and not arg.startswith("--"):
                flag, value = arg[:2], arg[2:]
            writing = flag in output_flags
        elif outputs == "all":
            writing = True
        elif outputs == "last":
            writing = writing or index == len(args) - 1
        elif outputs == "third_image":
            writing = writing or (len(images) >= 3 and index == len(args) - 1)
        elif outputs == "not_option_value":
            previous = args[index - 1] if index else ""
            reads = previous.split(":")[0] in _FFMPEG_READ_VALUE_FLAGS or previous.startswith("-/")
            writing = writing or not reads
        if command in _MAGICK_COMMANDS and value.lower()[:5] != "file:":
            value = _MAGICK_CODER_PREFIX_RE.sub("", value, count = 1)
        values = [value]
        if command == "ffmpeg" and "|" in value:
            values = [_FFMPEG_TEE_OPTIONS_RE.sub("", part) for part in value.split("|")]
        for value in values:
            if _looks_absolute(value) and (writing or not _BARE_SWITCH_RE.match(value)):
                operands.append((value, writing))
            elif not _looks_absolute(value):
                operands.extend((path, writing) for path in _substitution_operand_paths(value))
    return operands


def _terminal_path_operands(
    tokens,
    text = None,
    passed_on = False,
    *,
    scan_substitutions = True,
) -> "list[tuple[str, bool]]":
    """Only absolute operands are returned: relative ones land in the session workdir."""
    if not any(_PATH_HINT_RE.search(t) for t in tokens):
        return []
    # shlex does not split on < and >, so `echo X>/media/x` is one token.
    tokens = _split_attached_redirections(tokens, text)
    operands: "list[tuple[str, bool]]" = []
    segment: "list[str]" = []
    at_root = False
    outside: "list[bool]" = []
    start = 0
    if text and ("<" in text or ">" in text):
        operands.extend(_raw_redirection_targets(text))

    ends = None

    def names_go_on() -> bool:
        nonlocal ends
        if passed_on:
            return True
        if ends is None:
            ends = _group_ends(tokens)
        return _names_go_on(tokens, start, ends)

    def flush() -> None:
        nonlocal at_root
        if not segment:
            return
        operands.extend(_segment_path_operands(segment, at_root, names_go_on))
        if _token_command_base(segment[0]) in _DIRECTORY_CHANGE_COMMANDS:
            at_root = any(map(_is_filesystem_root, segment[1:]))
        segment.clear()

    scripts = []
    if scan_substitutions and text and ("$(" in text or "`" in text):
        scripts = _tools._command_substitutions(text)
    script_index = 0
    in_backticks = False
    pending_redirect = None
    pending_heredoc = False
    for index, token in enumerate(tokens):
        if (
            script_index < len(scripts)
            and ("$" in token or "`" in token)
            and ("'" not in text or not _token_is_always_quoted(token, text, double = False))
        ):
            # shlex splits unquoted $(...) before the opening parenthesis.
            split = (
                token.endswith("$")
                and index + 1 < len(tokens)
                and tokens[index + 1].startswith("(")
            )
            ticks = token.count("`")
            count = token.count("$(") + int(split) + (ticks + int(not in_backticks)) // 2
            if ticks % 2:
                in_backticks = not in_backticks
            for script in scripts[script_index : script_index + count]:
                operands.extend(_everything_read_by(script, at_root, True))
            script_index += count
        if pending_heredoc:
            # The word after `<<`/`<<<` is not opened, but a substitution inside it still runs.
            pending_heredoc = False
            if not _looks_separator_for_paths(token):
                operands.extend((path, False) for path in _substitution_operand_paths(token))
                continue
        if pending_redirect is not None:
            # `>| /abs` lexes as `>` then `|`; keep waiting for the target.
            if _looks_separator_for_paths(token):
                continue
            writing, pending_redirect = pending_redirect, None
            if at_root:
                token = _below_root(token)
            if _looks_absolute(token):
                operands.append((token, writing))
            continue
        # `magick \( in.png -resize 50% \) out.png`: an image stack, not a subshell.
        if token in ("(", ")") and _segment_runs_magick(segment):
            segment.append(token)
            continue
        if _looks_separator_for_paths(token):
            flush()
            for char in token:
                if char == "(":
                    outside.append(at_root)
                elif char == ")" and outside:
                    at_root = outside.pop()
            continue
        if _REDIR_HEREDOC_RE.match(token):
            pending_heredoc = True
            continue
        if _REDIR_WRITE_RE.match(token) or _REDIR_READ_RE.match(token):
            pending_redirect = bool(_REDIR_WRITE_RE.match(token))
            continue
        prefix = _REDIR_PREFIX_RE.match(token)
        if prefix:
            if _REDIR_HEREDOC_RE.match(prefix.group(0)):
                continue
            target = token[prefix.end() :]
            target = _below_root(target) if at_root else target
            if target and _looks_absolute(target):
                operands.append((target, ">" in prefix.group(0)))
            continue
        if not segment:
            start = index
        segment.append(token)
    flush()
    for script in scripts[script_index:]:
        operands.extend(_everything_read_by(script, at_root, True))
    if any("xargs" in t or "parallel" in t for t in tokens) and any(
        _token_command_base(t) in _PATH_FORWARDING_COMMANDS for t in tokens
    ):
        forwarded_write = _forwarded_command_writes(tokens)
        operands.extend((t, forwarded_write) for t in tokens if _looks_absolute(t))
    operands.extend(_directory_change_write_targets(tokens))
    nested = _split_backticks(tokens, text)
    if nested != list(tokens):
        operands.extend(_terminal_path_operands(nested, text, passed_on, scan_substitutions = False))
    if scan_substitutions and text and "(" in text:
        for body in _process_substitution_bodies(text):
            try:
                inner = shlex.split(body)
            except ValueError:
                inner = body.split()
            if inner:
                operands.extend(_terminal_path_operands(inner, body, True))
    return operands


def _everything_read_by(script: str, at_root: bool, passed_on: bool) -> "list[tuple[str, bool]]":
    lexer = shlex.shlex(script, posix = True, punctuation_chars = ";&|()")
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:
        tokens = script.split()
    found = _terminal_path_operands(["cd", "/", ";"] * at_root + tokens, script, passed_on)
    return found if at_root else [operand for operand in found if operand[0] == "/**"]


def _process_substitution_bodies(text: str) -> "list[str]":
    bodies: "list[str]" = []
    index = 0
    while index < len(text) - 1:
        if text[index] in "<>" and text[index + 1] == "(":
            depth = 0
            for end in range(index + 1, len(text)):
                if text[end] == "(":
                    depth += 1
                elif text[end] == ")":
                    depth -= 1
                    if depth == 0:
                        bodies.append(text[index + 2 : end])
                        index = end
                        break
            else:
                break
        index += 1
    return bodies


_ATTACHED_REDIR_RE = re.compile(r"(\d*(?:>>|>\||&>>|&>|>|<<<|<<|<))")


def _raw_redirection_targets(text: str) -> "list[tuple[str, bool]]":
    """Token rules get quoted and attached targets wrong, so this reads the raw command."""
    out: "list[tuple[str, bool]]" = []
    quote = ""
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and quote != "'":
            index += 2
            continue
        if quote:
            if char == quote:
                quote = ""
            index += 1
            continue
        if char in "'\"":
            quote = char
            index += 1
            continue
        if char not in "<>":
            index += 1
            continue
        start = index
        while index < len(text) and text[index] in "<>":
            index += 1
        operator = text[start:index]
        if operator.startswith("<<"):
            continue
        writing = ">" in operator
        while index < len(text) and text[index] in " \t":
            index += 1
        word = ""
        while index < len(text) and (quote or text[index] not in " \t\n;&|()"):
            char = text[index]
            if char == "\\" and quote != "'" and index + 1 < len(text):
                word += text[index + 1]
                index += 2
                continue
            if quote:
                if char == quote:
                    quote = ""
                else:
                    word += char
            elif char in "'\"":
                quote = char
            else:
                word += char
            index += 1
        if word and _looks_absolute(word):
            out.append((word, writing))
    return out


def _token_is_always_quoted(
    token: str,
    text: "str | None",
    *,
    double: bool = True,
) -> bool:
    if not text or not token:
        return False
    occurrences = text.count(token)
    if not occurrences:
        return False
    quoted = text.count(f"'{token}'")
    if double:
        quoted += text.count(f'"{token}"')
    return occurrences == quoted


def _split_backticks(tokens, text = None) -> "list[str]":
    if not any("`" in token for token in tokens):
        return list(tokens)
    out: "list[str]" = []
    for token in tokens:
        # Single quotes only: substitutions still run inside double quotes.
        if "`" not in token or _token_is_always_quoted(token, text, double = False):
            out.append(token)
            continue
        for index, piece in enumerate(token.split("`")):
            if index:
                out.append("(")
            out.extend(piece.split())
    return out


def _split_attached_redirections(tokens, text = None) -> "list[str]":
    if not any(("<" in t or ">" in t) for t in tokens):
        return list(tokens)
    out: "list[str]" = []
    for token in tokens:
        if "<" not in token and ">" not in token:
            out.append(token)
            continue
        if any(ch.isspace() for ch in token) or _token_is_always_quoted(token, text):
            out.append(token)
            continue
        prefix = _REDIR_PREFIX_RE.match(token)
        tail = token[prefix.end() :] if prefix else token
        if prefix and "<" not in tail and ">" not in tail:
            out.append(token)
            continue
        parts = [piece for piece in _ATTACHED_REDIR_RE.split(token) if piece]
        out.extend(parts if len(parts) > 1 else [token])
    return out


# Control words count as separators, or a segment starting with one goes unscanned.
_SHELL_CONTROL_WORDS = frozenset(
    """
    if then elif else fi for while until select do done case esac in { } !
    """.split()
)


_SHELL_GROUP_OPENERS = frozenset("if for while until select case {".split())
_SHELL_GROUP_CLOSERS = frozenset("fi done esac }".split())


def _looks_separator_for_paths(token: str) -> bool:
    return bool(token) and (all(ch in ";&|()" for ch in token) or token in _SHELL_CONTROL_WORDS)


def _segment_path_operands(segment, at_root: bool, names_go_on) -> "list[tuple[str, bool]]":
    index = 0
    while index < len(segment):
        token = segment[index]
        base = os.path.basename(token).lower()
        if _SHELL_ASSIGN_TOKEN_RE.match(token):
            index += 1
            continue
        if base in _tools._MULTICALL_BINARIES:
            index += 1
            continue
        if base not in _AUTO_SAFE_WRAPPERS:
            break
        index += 1
        while index < len(segment):
            candidate = segment[index]
            # A lone `-` is env's own option (implies -i); the command still follows.
            if candidate == "-" and base == "env":
                index += 1
                continue
            if candidate.startswith("-") and candidate != "-":
                index += 1
                takes_value = _WRAPPER_VALUE_FLAGS_BY_CMD.get(base)
                if (
                    candidate in (takes_value if takes_value else _WRAPPER_VALUE_FLAGS)
                    and index < len(segment)
                    and not segment[index].startswith("-")
                ):
                    index += 1
                continue
            if base in _WRAPPER_LEADING_VALUE_COMMANDS and _WRAPPER_LEADING_DURATION_RE.match(
                candidate
            ):
                index += 1
                continue
            break
    if index >= len(segment):
        return []
    command = os.path.basename(segment[index]).lower()
    if command.endswith(".exe"):
        command = command[: -len(".exe")]
    args = segment[index + 1 :]
    # A binary run by path is read; a trailing separator marks a directory, which keeps sed's /x/ out.
    launched = (
        [(segment[index], False)]
        if _looks_absolute(segment[index]) and not segment[index].endswith(("/", "\\"))
        else []
    )
    if command in _SHELLS:
        for before, script in zip(args, args[1:]):
            if re.fullmatch(r"-\w*c", before):
                forwarded = names_go_on()
                if at_root or forwarded:
                    launched.extend(_everything_read_by(script, at_root, forwarded))
    if at_root:
        args = [_below_root(arg) for arg in args]
    if command in _TEST_COMMANDS:
        operands = list(launched)
        for arg in _test_command_operands(args):
            if _looks_absolute(arg):
                operands.append((arg, False))
            else:
                operands.extend((path, False) for path in _substitution_operand_paths(arg))
        return operands
    sqlite_write = command == "sqlite3" and not any(
        arg in ("-readonly", "--readonly") for arg in args
    )
    read_cmd = (
        command in _PATH_READ_COMMANDS or command in _PATH_SCRIPT_COMMANDS or command == "sqlite3"
    )
    flag_only = command in _PATH_FLAG_ONLY_COMMANDS
    write_cmd = command in _PATH_WRITE_COMMANDS or sqlite_write
    if (
        write_cmd
        and command in _STDOUT_COMPRESSORS
        and any(
            arg in _STDOUT_FLAGS
            or (arg.startswith("-") and not arg.startswith("--") and "c" in arg.lstrip("-"))
            for arg in args
        )
    ):
        write_cmd = False
        read_cmd = True
    dest_last = command in _PATH_DEST_LAST_COMMANDS
    if not (read_cmd or write_cmd or dest_last or flag_only):
        if command in _classified_terminal_commands():
            return launched
        operands = launched + _unlisted_command_operands(command, args)
        starts = ["/"] if "locate" in command else args
        return operands + _whole_tree_below(command, args, starts, at_root, names_go_on)
    inplace = command in ("sed", "perl") and any(
        arg in _SED_INPLACE_FLAGS or arg.startswith("--in-place") or _clusters_inplace(arg)
        for arg in args
    )
    spec = _PATH_FLAG_SPECS.get(command, {})
    # tar scans c/r/u in args[0] and single-dash tokens only, as filenames may contain them.
    if command == "git" and "init" in args:
        after = args[args.index("init") + 1 :]
        target = next((arg for arg in after if not arg.startswith("-")), None)
        return launched + ([(target, True)] if target else [])
    if command in ("7z", "7za", "7zr"):
        # `7z a out.7z src`: the archive is the first positional.
        creating = bool(args) and args[0].lower() in _SEVENZIP_WRITE_COMMANDS
        archive_from_flag = False
        operands = launched + _seven_zip_operands(args, creating)
        return operands + _whole_tree_below(command, args, args, at_root, names_go_on)
    creating = command in _PATH_ARCHIVE_COMMANDS and (
        any(
            any(mode in arg.lstrip("-") for mode in _ARCHIVE_WRITE_SHORT_MODES)
            for index, arg in enumerate(args)
            if not arg.startswith("--") and (index == 0 or arg.startswith("-"))
        )
        or any(arg.split("=", 1)[0] in _ARCHIVE_CREATE_LONG_FLAGS for arg in args)
    )
    archive_from_flag = command in _PATH_ARCHIVE_COMMANDS and any(
        arg.split("=", 1)[0] in ("-f", "--file")
        or (arg.startswith("-") and not arg.startswith("--") and "f" in arg.lstrip("-"))
        for arg in args
    )
    directory_mode = command == "install" and any(
        arg == "-d"
        or arg == "--directory"
        or (arg.startswith("-") and not arg.startswith("--") and "d" in arg.lstrip("-"))
        for arg in args
    )
    skip = _PATH_ARG_SKIP.get(command, 0)
    operands: "list[tuple[str, bool]]" = list(launched)
    positionals: "list[str]" = []
    pattern_flags = _PATTERN_SUPPLYING_FLAGS.get(command, frozenset())
    if pattern_flags and any(
        arg.split("=", 1)[0] in pattern_flags or arg[:2] in pattern_flags for arg in args
    ):
        skip = 0
    tar_root = False

    def add_flag(kind, value):
        nonlocal tar_root
        if command == "tar" and kind == "extract_dir":
            tar_root = _is_filesystem_root(value)
        _add_flag_operand(operands, kind, value, write_cmd, creating)

    pending_flag = None
    for index, arg in enumerate(args):
        if pending_flag is not None:
            flag, pending_flag = pending_flag, None
            add_flag(spec.get(flag), arg)
            continue
        if arg.startswith("-") and arg != "-":
            # A flag value is always consumed, even data that looks like a path (cut -d /).
            name, sep, attached = arg.partition("=")
            if name in pattern_flags:
                skip = 0
            if name not in spec:
                name = _resolved_long_flag(spec, name) or name
            kind = spec.get(name)
            if sep and kind:
                add_flag(kind, attached)
                continue
            if not sep and kind:
                pending_flag = name
                continue
            flag, value = _short_flag_with_value(arg, spec)
            if flag in pattern_flags:
                skip = 0
            if flag and value:
                add_flag(spec.get(flag), value)
            elif flag:
                pending_flag = flag
            continue
        if skip > 0:
            if command not in _PATH_SKIP_FIRST_ARG_ONLY or index == 0:
                skip -= 1
                continue
            skip = 0
        positionals.append(_below_root(arg) if tar_root else arg)
    starts = []
    for position, arg in enumerate(positionals):
        if "=" in arg and not _looks_absolute(arg):
            arg = arg.split("=", 1)[1]
        if dest_last:
            writing = (
                directory_mode
                or command in _PATH_SOURCE_MUTATING_COMMANDS
                or (position == len(positionals) - 1 and len(positionals) > 1)
            )
        elif command in _PATH_DEST_FIRST_COMMANDS:
            writing = position == 0 or any(
                arg == "-m"
                or arg == "--move"
                or (arg.startswith("-") and not arg.startswith("--") and "m" in arg.lstrip("-"))
                for arg in args
            )
        else:
            # With `-f`, the first positional is a source, not the archive.
            writing = write_cmd or inplace or (creating and position == 0 and not archive_from_flag)
        if not _looks_absolute(arg):
            operands.extend((path, writing) for path in _substitution_operand_paths(arg))
            continue
        operands.append((arg, writing))
        if not writing:
            starts.append(arg)
    if command == "tar":
        starts, at_root = positionals, False
    return operands + _whole_tree_below(command, args, starts, at_root, names_go_on)


def _whole_tree_below(
    command: str, args, starts, at_root: bool, names_go_on
) -> "list[tuple[str, bool]]":
    if not _reads_whole_tree(command, args, names_go_on):
        return []
    starts = [path for path in starts if _looks_absolute(path)]
    if any(map(_is_filesystem_root, starts)) or (at_root and not starts):
        return [("/**", False)]
    return []


def _ctor_opens_for_write(node) -> bool:
    mode = next(
        (kw.value for kw in _call_keywords(node) if kw.arg == "mode"),
        node.args[1] if len(node.args) > 1 else None,
    )
    return (
        isinstance(mode, ast.Constant)
        and isinstance(mode.value, str)
        and any(char in mode.value for char in "wax+")
    )


def _subprocess_child_writes(tree) -> bool:
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if (getattr(node.func, "attr", None) or getattr(node.func, "id", None)) not in (
            _PY_PATH_SUBPROCESS_CALLS
        ):
            continue
        head = node.args[0] if node.args else None
        words = getattr(head, "elts", [head])
        first = next(
            (w.value for w in words if isinstance(w, ast.Constant) and isinstance(w.value, str)), ""
        )
        if _command_base_writes(
            _token_command_base(_shell_words(first)[0] if first.split() else "")
        ):
            return True
    return False


def _python_directory_change_targets(tree, operands) -> "list[tuple[str, bool]]":
    # `open` is not listed: the operand pass already reports its mode.
    writers = _PY_PATH_WRITE_CALLS | _PY_PATH_CONTENT_FIRST_CALLS
    if (
        not any(writing for _path, writing in operands)
        and not any(
            isinstance(node, ast.Call)
            and (getattr(node.func, "attr", None) or getattr(node.func, "id", None)) in writers
            for node in ast.walk(tree)
        )
        # A child given a relative path leaves no operand, so its write is only visible here.
        and not _subprocess_child_writes(tree)
    ):
        return []
    targets: "list[tuple[str, bool]]" = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if (getattr(node.func, "attr", None) or getattr(node.func, "id", None)) != "chdir":
            continue
        first = node.args[0] if node.args else None
        if isinstance(first, ast.Constant) and isinstance(first.value, str):
            targets.append((first.value, True))
    return targets


_INLINE_SEEN: "contextvars.ContextVar[dict | None]" = contextvars.ContextVar(
    "_INLINE_SEEN", default = None
)


def _inline_code_operands(source: str) -> "list[tuple[str, bool]]":
    seen = _INLINE_SEEN.get()
    if seen is None:
        token = _INLINE_SEEN.set({})
        try:
            return _inline_code_operands(source)
        finally:
            _INLINE_SEEN.reset(token)
    if source not in seen:
        try:
            seen[source] = _python_followed_operands(ast.parse(source))
        except Exception:  # noqa: BLE001
            seen[source] = []
    return list(seen[source])


def _shell_words(text: str) -> "list[str]":
    if not text:
        return []
    try:
        words = shlex.split(text)
    except ValueError:
        words = text.split()
    return words or [text]


def _seven_zip_operands(args, creating: bool) -> "list[tuple[str, bool]]":
    positionals = [arg for arg in args[1:] if not arg.startswith("-")]
    operands: "list[tuple[str, bool]]" = []
    for index, arg in enumerate(positionals):
        if _looks_absolute(arg):
            operands.append((arg, creating if index == 0 else False))
        else:
            operands.extend(
                (path, creating if index == 0 else False)
                for path in _substitution_operand_paths(arg)
            )
    return operands


_DIRECTORY_CHANGE_COMMANDS = frozenset({"cd", "pushd"})


def _resolved_long_flag(spec, name: str) -> "str | None":
    """GNU long options accept unambiguous abbreviations, so `cp --targ=` IS `--target-directory=`."""
    if not name.startswith("--") or len(name) < 3:
        return None
    matches = [flag for flag in spec if flag.startswith(name)]
    return matches[0] if len(matches) == 1 else None


def _command_base_writes(base: str) -> bool:
    return (
        base in _PATH_WRITE_COMMANDS
        or base in _PATH_DEST_LAST_COMMANDS
        or base in _PATH_ARCHIVE_COMMANDS
        or base in _EXTRA_WRITE_COMMANDS
        or base in _POSITIONAL_OUTPUT_COMMANDS
        or base in _COMMAND_OUTPUT_FLAGS
    )


_EXTRA_WRITE_COMMANDS = frozenset("rm rmdir touch truncate dd shred sed perl".split())
_FORWARDING_VALUE_FLAGS = frozenset("-a -d -E -e -I -i -L -l -n -P -s".split())


def _forwarded_command_writes(tokens) -> bool:
    for index, token in enumerate(tokens):
        if _token_command_base(token) not in _PATH_FORWARDING_COMMANDS:
            continue
        skip = False
        for candidate in tokens[index + 1 :]:
            if skip:
                skip = False
            elif candidate.startswith("-"):
                skip = candidate in _FORWARDING_VALUE_FLAGS
            else:
                return _command_base_writes(_token_command_base(candidate))
    return False


_INLINE_CODE_COMMANDS = frozenset("python python2 python3 sh bash zsh dash ksh".split())


def _nested_payload_writes(tokens, index: int) -> bool:
    payload = next((tokens[i + 1] for i in range(index, len(tokens) - 1) if tokens[i] == "-c"), "")
    if not payload:
        return False
    words = _shell_words(payload)
    if words and _command_base_writes(_token_command_base(words[0])):
        return True
    operands = _inline_code_operands(payload) or _terminal_path_operands(words, payload)
    return any(writing for _path, writing in operands)


def _directory_change_write_targets(tokens) -> "list[tuple[str, bool]]":
    targets: "list[str]" = []
    writes_after = False
    for index, token in enumerate(tokens):
        base = _token_command_base(token)
        if base in _DIRECTORY_CHANGE_COMMANDS:
            operand = tokens[index + 1] if index + 1 < len(tokens) else ""
            if _looks_absolute(operand):
                targets.append(operand)
            continue
        if not targets:
            continue
        if (
            _command_base_writes(base)
            or (base in _INLINE_CODE_COMMANDS and _nested_payload_writes(tokens, index))
            or _REDIR_WRITE_RE.match(token)
            or _REDIR_PREFIX_RE.match(token)
            and ">" in token
        ):
            writes_after = True
    return [(target, True) for target in targets] if writes_after else []


def _serializes_to_second_arg(func, module_aliases: "dict | None" = None) -> bool:
    if not isinstance(func, ast.Attribute):
        return False
    receiver = func.value
    while isinstance(receiver, ast.Attribute):
        receiver = receiver.value
    if not isinstance(receiver, ast.Name):
        return False
    name = (module_aliases or {}).get(receiver.id, receiver.id)
    return name in _PY_SERIALIZE_SECOND_ARG_MODULES


def _short_flag_with_value(arg: str, spec) -> "tuple[str | None, str | None]":
    """Cluster like -cf: only the last letter takes the value; None means the value is the next token."""
    if arg.startswith("--") or len(arg) < 2:
        return None, None
    head = arg[:2]
    if head in spec:
        return head, (arg[2:] or None)
    body = arg[1:]
    if body.isalpha():
        last = "-" + body[-1]
        return (last, None) if last in spec else (None, None)
    for index, char in enumerate(body):
        if not char.isalpha():
            break
    else:
        return None, None
    if index < 1:
        return None, None
    last = "-" + body[index - 1]
    value = body[index:]
    return (last, value or None) if last in spec else (None, None)


# shlex keeps a substitution as one non-absolute token, hiding the path the shell passes.
_SUBSTITUTION_RE = re.compile(r"\$\((.*?)\)|`([^`]*)`|\$\{([^{}]*)\}", re.DOTALL)


def _substitution_operand_paths(token: str) -> "list[str]":
    """Finds only literal absolute paths; dynamic output is a known gap."""
    paths: "list[str]" = []
    for match in _SUBSTITUTION_RE.finditer(token):
        inner = next((group for group in match.groups() if group), "")
        if not inner:
            continue
        try:
            words = shlex.split(inner)
        except ValueError:
            words = inner.split()
        paths.extend(word for word in words if _looks_absolute(word))
    return paths


def _add_flag_operand(operands, kind, value: str, write_cmd: bool, creating: bool) -> None:
    if not kind or kind == "skip" or not value:
        return
    if not _looks_absolute(value):
        writing_sub = kind == "write" or (write_cmd and kind != "archive")
        operands.extend((path, writing_sub) for path in _substitution_operand_paths(value))
        return
    if kind == "archive":
        writing = creating
    elif kind == "extract_dir":
        # tar -C is inverse to the archive: extract writes under it, create reads from it.
        writing = not creating
    else:
        writing = kind == "write" or write_cmd
    operands.append((value, writing))


def _terminal_reaches_outside_sandbox(tokens, text: "str | None" = None) -> bool:
    if not any(_ABSOLUTE_HINT_RE.search(token) for token in tokens):
        # A POSIX lex may have eaten the separators, so recheck Windows spellings in the raw text.
        if not (text and _WINDOWS_SPELLING_RE.search(text)):
            return False
    if any(
        _path_needs_approval(path, writing = writing)
        for path, writing in _terminal_path_operands(tokens, text)
    ):
        return True
    if not text or not _WINDOWS_SPELLING_RE.search(text):
        return False
    raw = _lex_keeping_backslashes(text)
    if raw is None or raw == list(tokens):
        return False
    return any(
        _path_needs_approval(path, writing = writing)
        for path, writing in _terminal_path_operands(raw, text)
    )


_WINDOWS_SPELLING_RE = re.compile(r"(?:^|[\s'\"=])[A-Za-z]:(?![:\s])|\\\\[^\\/]|(?:^|\s)\\[^\\/\s]")


def _lex_keeping_backslashes(text: str) -> "list[str] | None":
    if "\\;" in text:
        text = re.sub(r"(?<!\S)\\;", ";", text)
    try:
        lexer = shlex.shlex(text, posix = False, punctuation_chars = ";&|()")
        lexer.whitespace_split = True
        tokens = list(lexer)
    except ValueError:
        return None
    return [t[1:-1] if len(t) > 1 and t[0] == t[-1] and t[0] in "\"'" else t for t in tokens]


_ABSOLUTE_HINT_RE = re.compile(r"[/~\\]|^[A-Za-z]:|\bp?locate\b")


_PY_QUALIFIED_READ_CALLS = {
    library: frozenset(names.split())
    for library, names in {
        "numpy": "load",
        "np": "load",
        "torch": "load",
        "joblib": "load",
        "safetensors": "load_file safe_open",
        "datasets": "load_dataset load_from_disk",
        "Dataset": "from_csv from_json from_parquet from_text",
        "pyarrow": "open_file ParquetFile",
        "fitz": "open Document Pixmap",
        "pymupdf": "open Document Pixmap",
        "pdfplumber": "open",
        "pikepdf": "open",
        "Pdf": "open",
        "pymupdf4llm": "to_text",
        "docx": "Document",
        "docx2txt": "process",
        "pptx": "Presentation",
        "pypdf": "PdfReader",
        "PyPDF2": "PdfReader PdfFileReader",
        "pypdfium2": "PdfDocument",
        "pdfminer": "extract_text extract_pages",
        "soundfile": "read info blocks",
        "scipy": "read",
        "wavfile": "read",
        "AudioSegment": "from_wav from_mp3 from_ogg from_flv",
        "librosa": "load stream get_duration",
        "torchaudio": "load info",
        "torchcodec": "AudioDecoder VideoDecoder",
        "torchvision": "decode_image read_file read_video",
        "cv2": "VideoCapture",
        "whisper": "load_audio",
        "mlx_whisper": "transcribe",
        "mailbox": "mbox Maildir MH Babyl MMDF",
    }.items()
}
_PY_QUALIFIED_WRITE_CALLS = {
    library: frozenset({"write"}) for library in ("soundfile", "scipy", "wavfile")
}
_PY_MODULE_OPEN_CTORS = {"FileIO"}


_PY_PATH_OPENING_CTORS = frozenset({"ExcelFile", "HDFStore", "File", "Dataset", "SoundFile"})


_PY_INSTANCE_READ_CTORS = {
    "ConfigParser": frozenset({"read"}),
    "RawConfigParser": frozenset({"read"}),
    "SafeConfigParser": frozenset({"read"}),
    "load_model": frozenset({"transcribe"}),
    "WhisperModel": frozenset({"transcribe"}),
    "PdfWriter": frozenset({"append"}),
    "PdfMerger": frozenset({"append"}),
    "MarkItDown": frozenset({"convert"}),
}


_PY_RECURSIVE_READ_CALLS = frozenset("walk rglob glob iglob".split())


_PY_PATH_READ_CALLS = frozenset(
    """
    open_code read_text read_bytes getline getlines loadtxt genfromtxt fromfile read_csv
    read_table read_fwf read_parquet read_json read_excel read_pickle read_feather read_hdf
    read_stata read_sas read_orc read_xml read_html read_sql_table imread connect stat lstat
    exists lexists isfile isdir islink ismount is_file is_dir is_symlink getsize getmtime
    getctime getatime listdir scandir walk iterdir glob iglob rglob samefile realpath readlink
    load_workbook from_file imageio parse iterparse chdir open_memmap memmap get_data read_image
    loadmat open_workbook read_pdf convert_from_path read_epub add_picture insert_image
    VideoFileClip AudioFileClip scan_csv scan_parquet scan_ndjson scan_ipc read_ndjson read_ipc
    read_avro
    """.split()
)


_PY_PATH_WRITE_CALLS = frozenset(
    {
        # make_archive creates base_name + ext; its source dirs are in _PY_PATH_KWARGS_BY_CALL.
        "make_archive",
        "write_text",
        "write_bytes",
        "touch",
        "mkdir",
        "makedirs",
        "rename",
        "renames",
        "replace",
        "remove",
        "unlink",
        "rmdir",
        "removedirs",
        "rmtree",
        "chmod",
        "chown",
        "symlink",
        "symlink_to",
        "hardlink_to",
        "link",
        "truncate",
        "mkfifo",
        "mknod",
        "utime",
    }
)  # extended with `tools._AUTO_UNSAFE_PY_WRITE_METHODS` in `_bind`


# Extended with `tools._ARCHIVE_CTOR_NAMES` in `_bind`; mode is the second argument.
_PY_PATH_ARCHIVE_CTORS = frozenset({"TarFile", "tarfile", "SevenZipFile"})


# Destination is the second argument for these modules; numpy.save takes the path first.
_PY_PATH_SERIALIZE_CALLS = frozenset({"save", "dump", "save_file", "save_model"})


_PY_SERIALIZE_SECOND_ARG_MODULES = frozenset(
    {
        "torch",
        "joblib",
        "pickle",
        "cloudpickle",
        "dill",
        "safetensors",
        "st",
        "toml",
        "yaml",
        "json",
    }
)


_PY_PATH_CONTENT_FIRST_CALLS = frozenset({"write_text", "write_bytes", "write"})


# `tempfile` creators write into `dir` when given, else TMPDIR.
_PY_TEMPFILE_CALLS = frozenset(
    """mkstemp mkdtemp NamedTemporaryFile TemporaryFile TemporaryDirectory SpooledTemporaryFile""".split()
)


_PY_PATH_DEST_KWARGS = frozenset(
    {
        "dst",
        "dest",
        "destination",
        "target",
        "output",
        "out",
        "save_directory",
        "f",
        "extract_dir",
    }
)


# This scan cannot see a child process, so its argv is screened wholesale.
_PY_PATH_SUBPROCESS_CALLS = frozenset(
    {
        "run",
        "Popen",
        "call",
        "check_call",
        "check_output",
        "getoutput",
        "getstatusoutput",
        "system",
        "popen",
    }
)


_PY_PATH_MOVE_CALLS = frozenset({"move", "rename", "renames", "replace"})


# `os.symlink` target is checked as a write: the new name writes to it.
_PY_PATH_LINK_CALLS = frozenset({"link", "symlink"})


_PY_PATH_EXTRACT_CALLS = frozenset({"extract", "extractall"})


_PY_PATH_DEST_SECOND_CALLS = frozenset(
    {
        "copy",
        "copy2",
        "copyfile",
        "copytree",
        "copymode",
        "copystat",
        "move",
        "rename",
        "renames",
        "replace",
        "link",
        "symlink",
        "unpack_archive",
    }
)


_PY_PATH_KWARGS = (
    "path",
    "file",
    "filename",
    "filepath",
    "file_path",
    "fname",
    "name",
    "src",
    "source",
    "dst",
    "dest",
    "destination",
    "output",
    "out",
    "path_or_buf",
    "filepath_or_buffer",
    "save_directory",
    "directory",
    "folder",
    "dirname",
    "top",
)


# Path parameters only these callables use; elsewhere the same keyword may not be a path.
_PY_PATH_KWARGS_BY_CALL = {
    "read": ("filenames",),
    "open": ("fp",),
    "imread": ("fname",),
    "load": ("file", "uri", "f"),
    "glob": ("pathname", "root_dir"),
    "iglob": ("pathname", "root_dir"),
    "listdir": ("path",),
    "scandir": ("path",),
    "walk": ("top",),
    "read_excel": ("io",),
    "make_archive": ("root_dir", "base_dir"),
    "Document": ("docx",),
    "Presentation": ("pptx",),
    "PdfReader": ("stream",),
    "extract_text": ("pdf_file",),
    "convert_from_path": ("pdf_path",),
    "transcribe": ("audio",),
    "load_dataset": ("data_files", "data_dir"),
}


_PY_PATH_EXTRA_READ_POSITIONS = {"make_archive": (2, 3)}


_PY_ALIASABLE_PATH_CALLS = (
    frozenset({"open", "fdopen"})
    | _PY_PATH_READ_CALLS
    | _PY_PATH_WRITE_CALLS
    | _PY_PATH_DEST_SECOND_CALLS
    | _PY_PATH_SERIALIZE_CALLS
    | _PY_PATH_CONTENT_FIRST_CALLS
    | _PY_PATH_ARCHIVE_CTORS
    | _PY_PATH_SUBPROCESS_CALLS
)


def _python_function_aliases(tree, module_aliases: "dict | None" = None) -> dict:
    aliases: dict = {}
    assigned: dict = {}
    seen_twice: "set[str]" = set()
    for node in _tree_nodes(tree):
        if isinstance(node, ast.ImportFrom):
            for entry in node.names:
                if entry.asname and entry.name in _PY_ALIASABLE_PATH_CALLS:
                    aliases[entry.asname] = entry.name
            continue
        # `reader: object = open` binds exactly what the unannotated form does.
        if isinstance(node, ast.AnnAssign):
            if node.value is None or not isinstance(node.target, ast.Name):
                continue
            node = ast.Assign(targets = [node.target], value = node.value)
        if not isinstance(node, ast.Assign):
            continue
        value = node.value
        if isinstance(value, ast.Name):
            real = value.id
        elif isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name):
            receiver = value.value.id
            receiver = (module_aliases or {}).get(receiver, receiver)
            real = value.attr if receiver in _PY_MODULE_PATH_RECEIVERS else None
        else:
            real = None
        for target in node.targets:
            if not isinstance(target, ast.Name):
                continue
            # A rebinding does not undo earlier calls: keep the first modelled binding (fail closed).
            if target.id in seen_twice:
                if real and real != target.id:
                    assigned.setdefault(target.id, real)
                continue
            seen_twice.add(target.id)
            if real and real != target.id:
                assigned[target.id] = real
    for name, real in assigned.items():
        aliases.setdefault(name, real)
    resolved: dict = {}
    for name, real in aliases.items():
        seen = {name}
        while real in aliases and real not in seen:
            seen.add(real)
            real = aliases[real]
        if real in _PY_ALIASABLE_PATH_CALLS:
            resolved[name] = real
    return resolved


def _python_module_aliases(tree) -> dict:
    aliases: dict = {}
    assigned: "list[tuple[str, str]]" = []
    for node in _tree_nodes(tree):
        if isinstance(node, ast.ImportFrom):
            for entry in node.names:
                if entry.asname and (
                    entry.name in _PY_MODULE_PATH_RECEIVERS
                    or entry.name in _PY_QUALIFIED_READ_CALLS
                ):
                    aliases[entry.asname] = entry.name
            continue
        # `stream = io` aliases a module; resolved after the walk since the import may come later.
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Name):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id != node.value.id:
                    assigned.append((target.id, node.value.id))
        if not isinstance(node, ast.Import):
            continue
        for entry in node.names:
            root = entry.name.split(".", 1)[0]
            aliases[entry.asname or root] = root
    bound_twice = {name for name, _ in assigned if sum(1 for n, _ in assigned if n == name) > 1}
    for name, source in assigned:
        if name in bound_twice or name in aliases:
            continue
        seen = {name}
        while source in dict(assigned) and source not in seen and source not in aliases:
            seen.add(source)
            source = dict(assigned)[source]
        root = aliases.get(source, source)
        if root in _PY_MODULE_PATH_RECEIVERS:
            aliases[name] = root
    return aliases


def _chained_instance_reader_methods(receiver, module_aliases: "dict | None" = None) -> frozenset:
    if not isinstance(receiver, ast.Call):
        return frozenset()
    func = receiver.func
    if isinstance(func, ast.Attribute):
        name = func.attr
    elif isinstance(func, ast.Name):
        name = (module_aliases or {}).get(func.id, func.id)
    else:
        return frozenset()
    return _PY_INSTANCE_READ_CTORS.get(name, frozenset())


# ZipFile.write and TarFile.add read from disk, unlike f.write(data).
_PY_ARCHIVE_SOURCE_CALLS = frozenset({"write", "writeall", "add"})
_PY_ARCHIVE_MEMBER_CTORS = frozenset({"ZipFile", "TarFile", "SevenZipFile"})


_PY_MODE_CALLS = (
    frozenset({"open", "fdopen"})
    | _PY_MODULE_OPEN_CTORS
    | _PY_PATH_OPENING_CTORS
    | _PY_ARCHIVE_MEMBER_CTORS
)


def _python_archive_ctor_names(tree) -> "set[str]":
    names: "set[str]" = set()
    for node in _tree_nodes(tree):
        if isinstance(node, ast.ImportFrom) and node.module in ("tarfile", "zipfile"):
            for entry in node.names:
                if entry.name in ("open", "ZipFile", "TarFile"):
                    names.add(entry.asname or entry.name)
    return names


def _is_archive_ctor_call(
    node,
    module_aliases = None,
    local_ctors = frozenset(),
) -> bool:
    if not isinstance(node, ast.Call):
        return False
    func = node.func
    if isinstance(func, ast.Attribute):
        receiver = func.value
        base = receiver.id if isinstance(receiver, ast.Name) else ""
        base = (module_aliases or {}).get(base, base)
        return func.attr in _PY_ARCHIVE_MEMBER_CTORS or (
            func.attr == "open" and base in ("tarfile", "zipfile")
        )
    if isinstance(func, ast.Name):
        return (
            func.id in local_ctors
            or (module_aliases or {}).get(func.id, func.id) in _PY_ARCHIVE_MEMBER_CTORS
        )
    return False


def _python_archive_object_names(
    tree,
    module_aliases = None,
    local_ctors = frozenset(),
) -> "set[str]":
    names: "set[str]" = set()

    def bind(target, value) -> None:
        if isinstance(target, ast.Name) and _is_archive_ctor_call(
            value, module_aliases, local_ctors
        ):
            names.add(target.id)

    for node in _tree_nodes(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                bind(target, node.value)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            bind(node.target, node.value)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                bind(item.optional_vars, item.context_expr)
    return names


def _python_instance_reader_names(tree) -> dict:
    ctors = dict(_PY_INSTANCE_READ_CTORS)
    for node in _tree_nodes(tree):
        if isinstance(node, ast.ImportFrom):
            for entry in node.names:
                if entry.asname and entry.name in _PY_INSTANCE_READ_CTORS:
                    ctors[entry.asname] = _PY_INSTANCE_READ_CTORS[entry.name]
    names: dict = {}
    for node in _tree_nodes(tree):
        if isinstance(node, ast.AnnAssign) and node.value is not None:
            if not isinstance(node.target, ast.Name):
                continue
            node = ast.Assign(targets = [node.target], value = node.value)
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        func = node.value.func
        ctor = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        methods = ctors.get(ctor)
        if not methods:
            continue
        for target in node.targets:
            if isinstance(target, ast.Name):
                names[target.id] = methods
    return names


def _python_qualified_names(tree) -> "dict[str, tuple[str, str]]":
    names: "dict[str, tuple[str, str]]" = {}
    for node in _tree_nodes(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        library = (node.module or "").split(".")[0]
        reads = _PY_QUALIFIED_READ_CALLS.get(library, ())
        writes = _PY_QUALIFIED_WRITE_CALLS.get(library, ())
        for entry in node.names:
            if entry.name in reads or entry.name in writes:
                names[entry.asname or entry.name] = (library, entry.name)
    return names


def _python_receiver_library(receiver, module_aliases) -> str:
    while isinstance(receiver, ast.Attribute):
        receiver = receiver.value
    root = getattr(receiver, "id", "")
    return module_aliases.get(root, root)


# Filesystem ops only on a path receiver: `text.replace(a, b)` touches no file.
_PY_AMBIGUOUS_PATH_METHODS = frozenset({"replace", "remove"})


def _receiver_is_a_path_object(receiver, ctors, path_objects) -> bool:
    while isinstance(receiver, ast.Attribute):
        receiver = receiver.value
    if isinstance(receiver, ast.Call):
        func = receiver.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        return name in ctors
    if isinstance(receiver, ast.Name):
        return receiver.id in path_objects
    return False


def _python_path_object_names(tree, ctors) -> "set[str]":
    names: "set[str]" = set()

    def bind(target, value) -> None:
        if not isinstance(target, ast.Name) or not isinstance(value, ast.Call):
            return
        func = value.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if name in ctors:
            names.add(target.id)

    for node in _tree_nodes(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                bind(target, node.value)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            bind(node.target, node.value)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                bind(item.optional_vars, item.context_expr)
    return names


def _python_path_fold_aliases(tree) -> "tuple[set, set]":
    ctors = set(_PATH_CTORS)
    joins: "set[str]" = set()
    for node in _tree_nodes(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for entry in node.names:
                local = entry.asname or entry.name
                if entry.name in _PATH_CTORS:
                    ctors.add(local)
                elif entry.name == "join" and (module == "os.path" or module.endswith(".path")):
                    joins.add(local)
            continue
        # `P = Path` / `j = os.path.join` bind like an import alias.
        if not isinstance(node, ast.Assign):
            continue
        value = node.value
        if isinstance(value, ast.Name):
            source = value.id
        elif isinstance(value, ast.Attribute):
            source = value.attr
        else:
            continue
        for target in node.targets:
            if not isinstance(target, ast.Name) or target.id == source:
                continue
            if source in ctors:
                ctors.add(target.id)
            elif source in joins or source == "join":
                joins.add(target.id)
    return ctors, joins


def _python_path_bindings(
    tree,
    ctors = None,
    joins = None,
    known = None,
) -> dict:
    bindings: dict = dict(known or {})
    extra: "dict[str, list[str]]" = {}
    for node in _tree_nodes(tree):
        if isinstance(node, ast.Assign):
            targets, value = list(node.targets), node.value
        elif isinstance(node, ast.NamedExpr):
            targets, value = [node.target], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        pairs = []
        for target in targets:
            if isinstance(target, ast.Tuple) and isinstance(value, (ast.Tuple, ast.List)):
                pairs.extend(zip(target.elts, value.elts))
            else:
                pairs.append((target, value))
        for target, bound in pairs:
            if not isinstance(target, ast.Name):
                continue
            try:
                folded = _folded_path(bound, bindings, ctors, joins)
            except Exception:  # noqa: BLE001 - folding is best effort
                continue
            # Fold each alternate of a derived name, or an outside path is missed.
            derived: "list[str]" = []
            if extra:
                for used in {n.id for n in ast.walk(bound) if isinstance(n, ast.Name)}:
                    for alternate in _capped_alternates(extra.get(used, ())):
                        try:
                            other = _folded_path(bound, {**bindings, used: alternate}, ctors, joins)
                        except Exception:  # noqa: BLE001 - folding is best effort
                            continue
                        if isinstance(other, str) and other and "\x00" not in other:
                            derived.append(other)
            if not isinstance(folded, str) or not folded or "\x00" in folded:
                for candidate in _capped_alternates(derived):
                    extra.setdefault(target.id, []).append(candidate)
                continue
            if target.id in bindings and bindings[target.id] != folded:
                extra.setdefault(target.id, []).append(folded)
            else:
                bindings[target.id] = folded
            for candidate in _capped_alternates(derived):
                if candidate != bindings.get(target.id):
                    extra.setdefault(target.id, []).append(candidate)
    if extra:
        bindings[_REBOUND_PATHS_KEY] = extra
    return bindings


# Private key inside the bindings map holding `name -> [other paths it was bound to]`.
_REBOUND_PATHS_KEY = "\x00__rebound__"


# Private key inside the bindings map: `.parent` of a known path folds to its folder.
_PLAIN_PARENTS_KEY = "\x00__parents__"


def _python_parents_are_plain(tree, bindings) -> bool:
    """Whether every known path has one value and none is resolved, so `.parent` only cuts text."""
    bound: set = set()
    for node in _tree_nodes(tree):
        if isinstance(node, ast.Attribute):
            if node.attr in _PATH_PASSTHROUGH_ATTRS:
                return False
            continue
        if isinstance(node, ast.Name):
            names = () if isinstance(node.ctx, ast.Load) else (node.id,)
        elif isinstance(node, ast.arg):
            names = (node.arg,)
        else:
            names = tuple(getattr(node, field, None) for field in ("name", "asname", "rest"))
        for name in names:
            if name in _PATH_PASSTHROUGH_ATTRS or (name in bound and name in bindings):
                return False
            bound.add(name)
    return True


_MAX_REBOUND_ALTERNATES = 8


_MAX_REBOUND_NAMES = 3


def _capped_alternates(values) -> "list[str]":
    """Approval-needing paths rank first, so the cap does not drop them for harmless ones."""
    values = list(values)
    if len(values) <= _MAX_REBOUND_ALTERNATES:
        return values

    ranked: "list[list[str]]" = [[], [], []]
    for value in values:
        ranked[_approval_rank(value)].append(value)
    return (ranked[0] + ranked[1] + ranked[2])[:_MAX_REBOUND_ALTERNATES]


def _approval_rank(value: str) -> int:
    if _path_needs_approval(value):
        return 0
    return 1 if _looks_absolute(value) and _path_needs_approval(value, writing = True) else 2


_WINDOWS_OWN_ROOTS = tuple(
    root.lower() + "\\" for root in _SYSTEM_READ_SILENT_ROOTS if root.startswith("C:")
)


def _windows_folder_elsewhere(text: str) -> bool:
    return os.sep == "/" and text.replace("/", "\\").lower().startswith(_WINDOWS_OWN_ROOTS)


def _sequence_elements(node, containers) -> "list":
    if node is None:
        return []
    if isinstance(node, (ast.List, ast.Tuple)):
        return list(node.elts)
    if isinstance(node, ast.Dict):
        return [e for value in node.values for e in _sequence_elements(value, containers)]
    if isinstance(node, ast.Name) and node.id in containers:
        return [ast.Constant(value = path) for path in containers[node.id]]
    return [node]


def _sqlite_opens_read_only(node, given = None) -> bool:
    first = given if given is not None else (node.args[0] if node.args else None)
    if not isinstance(first, ast.Constant) or not isinstance(first.value, str):
        return False
    lowered = first.value.lower()
    return lowered.startswith("file:") and ("mode=ro" in lowered or "immutable=1" in lowered)


def _call_keywords(node) -> "list":
    keywords = list(node.keywords)
    for keyword in node.keywords:
        if keyword.arg is not None or not isinstance(keyword.value, ast.Dict):
            continue
        for key, value in zip(keyword.value.keys, keyword.value.values):
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                keywords.append(ast.keyword(arg = key.value, value = value))
    return keywords


def _python_fileinput_readers(tree) -> "set[str]":
    names: "set[str]" = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "fileinput":
            for entry in node.names:
                if entry.name in ("input", "FileInput"):
                    names.add(entry.asname or entry.name)
    return names


def _python_container_nodes(tree) -> dict:
    containers: dict = {}
    for node in _tree_nodes(tree):
        if isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        elif isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        else:
            continue
        if not isinstance(value, (ast.List, ast.Tuple, ast.Dict)):
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                containers.setdefault(target.id, []).append(value)
    return containers


def _literal_container_paths(node) -> "list[str]":
    if isinstance(node, (ast.List, ast.Tuple)):
        elements = node.elts
    elif isinstance(node, ast.Dict):
        elements = node.values
    else:
        return []
    return [
        element.value
        for element in elements
        if isinstance(element, ast.Constant)
        and isinstance(element.value, str)
        and _looks_absolute(element.value)
    ]


def _subscript_literal_paths(node, containers) -> "list[str]":
    target = node.value
    paths = (
        list(containers.get(target.id, ()))
        if isinstance(target, ast.Name)
        else _literal_container_paths(target)
    )
    index = node.slice
    if isinstance(index, ast.Constant) and isinstance(index.value, int) and paths:
        exact = _exact_indexed_path(target, containers, index.value)
        if exact is not None:
            return [exact]
    return _capped_alternates(paths)


def _exact_indexed_path(target, containers, index: int) -> "str | None":
    if isinstance(target, (ast.List, ast.Tuple)):
        elements = target.elts
    else:
        return None
    if not all(
        isinstance(element, ast.Constant) and isinstance(element.value, str) for element in elements
    ):
        return None
    try:
        value = elements[index].value
    except IndexError:
        return None
    return value if _looks_absolute(value) else None


_PY_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _python_opens_printed(tree, prints, opened, module_aliases) -> bool:
    nodes = list(_tree_nodes(tree))
    functions: dict = {}
    home: dict = {}
    local: set = set()
    for node in nodes:
        inside, targets = [], []
        if isinstance(node, _PY_FUNCTIONS):
            functions.setdefault(getattr(node, "name", node), []).append(node)
            inside = ast.iter_child_nodes(node)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            inside, targets = node.body, [node.target]
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            inside, targets = node.body, [w.optional_vars for w in node.items if w.optional_vars]
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            inside, targets = ast.iter_child_nodes(node), [loop.target for loop in node.generators]
        elif isinstance(node, ast.ClassDef):
            starts = [f for f in node.body if getattr(f, "name", "") == "__init__"]
            functions.setdefault(node.name, []).extend(starts)
        for part in (*inside, *targets):
            home.update(dict.fromkeys(ast.walk(part), node))
        local.update((node, getattr(p, "id", None)) for part in targets for p in ast.walk(part))

    def in_function(node):
        node = home.get(node)
        while node and not isinstance(node, _PY_FUNCTIONS):
            node = home.get(node)
        return node

    for node in nodes:
        if isinstance(node, ast.arg):
            local.add((home.get(node), node.arg))
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            local.add((in_function(node), node.id))

    def named(node):
        while isinstance(node, (ast.Subscript, ast.Starred)):
            node = node.value
        if isinstance(node, ast.Attribute) and getattr(node.value, "id", "") not in module_aliases:
            return "." + node.attr
        if not isinstance(node, ast.Name):
            return node
        place = home.get(node)
        while place and (place, node.id) not in local:
            place = home.get(place)
        return place, node.id

    def parts(node) -> set:
        return set(map(named, ast.walk(node)))

    moves = []
    for node in nodes:
        source = getattr(node, "value", getattr(node, "iter", getattr(node, "context_expr", None)))
        target = getattr(node, "target", getattr(node, "optional_vars", None))
        stored = [
            piece
            for goal in getattr(node, "targets", [target])
            for piece in (ast.walk(goal) if goal else ())
            if isinstance(getattr(piece, "ctx", None), ast.Store)
        ]
        if source and stored:
            left = [(in_function(piece), getattr(piece, "id", None)) for piece in stored]
            moves.append((parts(source), [*map(named, stored), *left]))
        function = in_function(node)
        if isinstance(node, (ast.Return, ast.Yield, ast.YieldFrom)) and source and function:
            name = getattr(function, "name", "")
            moves.append((parts(source), [(None, name), "." + name]))
        if not isinstance(node, ast.Call):
            continue
        given = [*node.args, *(keyword.value for keyword in node.keywords)]
        if getattr(node.func, "attr", "") in ("append", "extend", "add", "insert", "update"):
            moves.extend((parts(value), [named(node.func.value)]) for value in given)
        for index, called in enumerate((node.func, *node.args)):
            name = getattr(called, "attr", getattr(called, "id", called))
            for function in functions.get(name, ()):
                names = [arg.arg for arg in (*function.args.posonlyargs, *function.args.args)]
                pairs = zip(names[names[:1] == ["self"] :], node.args[index:])
                pairs = [*pairs, *((keyword.arg, keyword.value) for keyword in node.keywords)]
                moves.extend((parts(value), [(function, name)]) for name, value in pairs)

    reached, before = set(prints), 0
    while len(reached) > before:
        before = len(reached)
        for source, targets in moves:
            if not reached.isdisjoint(source):
                reached.update(targets)
    return any(not reached.isdisjoint(parts(node)) for node in opened)


def _python_path_aliases(tree):
    ctors, joins = _python_path_fold_aliases(tree)
    modules = _python_module_aliases(tree)
    return ctors, joins, modules, _python_function_aliases(tree, modules)


def _python_path_operands(
    tree,
    aliases = None,
    *,
    parents: bool = False,
) -> "list[tuple[str, bool]]":
    """`parents` reads `.parent` of a literal path as its folder instead of as an escape."""
    ctors, joins, module_aliases, function_aliases = aliases or _python_path_aliases(tree)
    qualified_names = _python_qualified_names(tree)
    instance_readers = _python_instance_reader_names(tree)
    bindings = _python_path_bindings(tree, ctors, joins)
    if parents and _python_parents_are_plain(tree, bindings):
        bindings = _python_path_bindings(tree, ctors, joins, {_PLAIN_PARENTS_KEY: "."})
    rebound = bindings.get(_REBOUND_PATHS_KEY) or {}
    # Function aliases (`from zipfile import ZipFile as Z`) count like module ones.
    archive_aliases = {**module_aliases, **function_aliases}
    archive_ctors = _python_archive_ctor_names(tree)
    path_objects = _python_path_object_names(tree, ctors)
    archive_objects = _python_archive_object_names(tree, archive_aliases, archive_ctors)
    container_nodes = _python_container_nodes(tree)
    containers = {
        name: paths
        for name, nodes in container_nodes.items()
        if (paths := [path for node in nodes for path in _literal_container_paths(node)])
    }
    fileinput_readers = _python_fileinput_readers(tree)
    operands: "list[tuple[str, bool]]" = []
    prints: list = []
    opened: list = []

    def is_root(node) -> bool:
        return _is_filesystem_root(_folded_path(node, bindings, ctors, joins) or "")

    at_root = any(
        "chdir" in (getattr(node.func, "attr", ""), getattr(node.func, "id", ""))
        and any(map(is_root, node.args[:1]))
        for node in _tree_nodes(tree)
        if isinstance(node, ast.Call)
    )

    def add_subprocess_operands(call) -> None:
        """Shell operand scanning judges `cp a /etc/b` a write, not a read."""
        words: "list[str]" = []
        keywords = _call_keywords(call)
        root_cwds = {k.value for k in keywords if k.arg == "cwd" and is_root(k.value)}
        argv = [*call.args, *(k.value for k in keywords if k.arg in ("args", "cmd", "command"))]
        for argument in (*call.args, *(k.value for k in call.keywords)):
            for piece in ast.walk(argument):
                if piece in root_cwds:
                    continue
                if isinstance(piece, ast.Constant) and isinstance(piece.value, str):
                    words.extend(_shell_words(piece.value))
                elif isinstance(piece, ast.Name):
                    # Split a folded command string so `subprocess.run(cmd, shell = True)` is scanned.
                    folded = bindings.get(piece.id)
                    if isinstance(folded, str) and folded:
                        words.extend(_shell_words(folded))
                    for path in rebound.get(piece.id, ()):
                        words.extend(_shell_words(path))
        # `executable =` launches that binary; argv[0] is only the child's name for itself.
        for keyword in keywords:
            if keyword.arg == "executable":
                add(keyword.value, False)
        head = argv[0] if argv else None
        if isinstance(head, (ast.List, ast.Tuple)) or (
            isinstance(head, ast.Name) and head.id in containers
        ):
            argv0 = next(iter(_sequence_elements(head, containers)), None)
            if argv0 is not None:
                add(argv0, False)
        elements = _sequence_elements(head, containers) if head else []
        literals = [
            e.value for e in elements if isinstance(e, ast.Constant) and isinstance(e.value, str)
        ]
        for index, literal in enumerate(literals[:-1]):
            if (
                literal in ("-c", "-e")
                and _token_command_base(literals[0]) in _PATH_SCRIPT_COMMANDS
            ):
                operands.extend(_inline_code_operands(literals[index + 1]))
        if words:
            command = ["cd", "/", ";"] + words if at_root or root_cwds else words
            operands.extend(_terminal_path_operands(command))
            bases = set(map(_token_command_base, words))
            if any(_listing_actions(base, words) for base in bases):
                if ("/**", False) in _terminal_path_operands(command, passed_on = True):
                    prints.append(call)
            opened.extend(argv)
            if _opens_listed_files(words):
                opened.extend(k.value for k in keywords if k.arg in ("stdin", "input"))
            if _classified_terminal_commands().isdisjoint(bases):
                operands.extend((word, False) for word in words if _looks_absolute(word))

    def add(node, writing: bool) -> None:
        if node is None:
            return
        opened.append(node)
        if isinstance(node, ast.NamedExpr):
            node = node.value
        if isinstance(node, ast.Starred):
            for element in _sequence_elements(node.value, containers):
                if element is not node.value:
                    add(element, writing)
            return
        try:
            folded = _folded_path(node, bindings, ctors, joins)
        except Exception:  # noqa: BLE001
            return
        if isinstance(folded, str) and folded:
            operands.append((folded, writing))
        elif isinstance(node, ast.Subscript):
            for path in _subscript_literal_paths(node, containers):
                operands.append((path, writing))
        # Order is not tracked, so every value a rebound name held counts.
        if isinstance(node, ast.Name) and node.id in rebound:
            operands.extend((path, writing) for path in rebound[node.id])
            return
        names = [
            piece.id
            for piece in ast.walk(node)
            if isinstance(piece, ast.Name) and piece.id in rebound
        ]
        for rebound_name in list(dict.fromkeys(names))[:_MAX_REBOUND_NAMES]:
            for alternate in rebound[rebound_name]:
                try:
                    refolded = _folded_path(
                        node, {**bindings, rebound_name: alternate}, ctors, joins
                    )
                except Exception:  # noqa: BLE001 - folding is best effort
                    continue
                if isinstance(refolded, str) and refolded and refolded != folded:
                    operands.append((refolded, writing))

    for node in _tree_nodes(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute):
            name = func.attr
            library = _python_receiver_library(func.value, module_aliases)
        elif isinstance(func, ast.Name):
            # `from io import open as fopen` leaves a plain Name in no table; resolve it back.
            library, name = qualified_names.get(
                func.id, ("", function_aliases.get(func.id, func.id))
            )
        else:
            continue
        first = node.args[0] if node.args else None
        second = node.args[1] if len(node.args) > 1 else None
        is_method = isinstance(func, ast.Attribute)
        receiver_name = (
            module_aliases.get(getattr(func.value, "id", ""), getattr(func.value, "id", ""))
            if is_method
            else ""
        )
        module_receiver = is_method and receiver_name in _PY_MODULE_PATH_RECEIVERS
        writing_default = name in _PY_PATH_WRITE_CALLS
        if name in _PY_MODULE_OPEN_CTORS and receiver_name in _PY_MODULE_OPEN_RECEIVERS:
            add(first, _open_call_writes(node, mode_index = 1))
        elif name in ("open", "fdopen") and (
            name not in _PY_QUALIFIED_READ_CALLS.get(library, ())
            or _ctor_opens_for_write(node)
            # The import may belong to another scope, so a bare open() may be the builtin.
            or (
                not is_method
                and func.id == "open"
                and not isinstance(second, (ast.List, ast.Tuple))
            )
        ):
            # Method calls: mode first. Module functions (io.open, gzip.open): path first.
            receiver = receiver_name
            tail = func.value.attr if is_method and isinstance(func.value, ast.Attribute) else ""
            path_is_receiver = is_method and not (
                receiver in _PY_MODULE_OPEN_RECEIVERS or tail in _PY_MODULE_OPEN_RECEIVERS
            )
            writing = _open_call_writes(node, mode_index = 0 if path_is_receiver else 1) or (
                receiver in ("os", "posix")
            )
            writing_default = writing
            add(func.value if path_is_receiver else first, writing)
        elif name in _PY_PATH_ARCHIVE_CTORS:
            writing = _open_call_writes(node, mode_index = 1)
            writing_default = writing
            add(first, writing)
        elif name in _PY_PATH_SUBPROCESS_CALLS:
            add_subprocess_operands(node)
        elif (
            name in _PY_AMBIGUOUS_PATH_METHODS
            and is_method
            and not module_receiver
            and not _receiver_is_a_path_object(func.value, ctors, path_objects)
        ):
            continue
        elif name in _PY_PATH_DEST_SECOND_CALLS:
            # As a method the receiver is the source; `os.rename(...)` is the function form.
            receiver_is_path = is_method and not module_receiver
            # A move removes its source, so that side is a write too; a copy leaves it alone.
            add(
                func.value if receiver_is_path else first,
                name in _PY_PATH_MOVE_CALLS or name in _PY_PATH_LINK_CALLS,
            )
            add(first if receiver_is_path else second, True)
        elif name in _PY_PATH_SERIALIZE_CALLS and _serializes_to_second_arg(func, module_aliases):
            add(second, True)
        elif name in _PY_PATH_EXTRACT_CALLS:
            add(second if name == "extract" else first, True)
            for keyword in _call_keywords(node):
                if keyword.arg == "path":
                    add(keyword.value, True)
        elif (
            name in _PY_ARCHIVE_SOURCE_CALLS
            and is_method
            and (
                receiver_name in archive_objects
                or _is_archive_ctor_call(func.value, module_aliases)
            )
        ):
            add(first, False)
        elif name in _PY_QUALIFIED_WRITE_CALLS.get(library, ()):
            writing_default = True
            add(first, True)
        elif name in _PY_PATH_CONTENT_FIRST_CALLS:
            add(func.value if is_method else None, True)
        elif name in _PY_PATH_WRITE_CALLS:
            add(first, True)
            if is_method:
                add(func.value, True)
                # `table.to_csv("a.csv")` opens none of the names in the table.
                if name in _tools._AUTO_UNSAFE_PY_WRITE_METHODS:
                    opened.pop()
        elif is_method and (
            name in instance_readers.get(receiver_name, ())
            or name in _chained_instance_reader_methods(func.value, module_aliases)
        ):
            for element in _sequence_elements(first, containers):
                add(element, False)
        elif name in _PY_QUALIFIED_READ_CALLS.get(library, ()):
            for element in (first, *_sequence_elements(first, containers)):
                add(element, False)
        elif (name in ("input", "FileInput") and is_method and receiver_name == "fileinput") or (
            not is_method and func.id in fileinput_readers
        ):
            given = first
            if given is None:
                given = next((kw.value for kw in _call_keywords(node) if kw.arg == "files"), None)
            for element in _sequence_elements(given, containers):
                add(element, False)
        elif name in ("connect", "Connection") and receiver_name in ("sqlite3", "apsw"):
            # sqlite creates a missing file, so this is a write unless the URI is read-only.
            given = first
            if given is None:
                given = next(
                    (kw.value for kw in _call_keywords(node) if kw.arg in ("database", "filename")),
                    None,
                )
            add(given, not _sqlite_opens_read_only(node, given))
        elif name in _PY_TEMPFILE_CALLS:
            # Without `dir` the file lands in the sandbox TMPDIR, which is silent.
            add(next((kw.value for kw in _call_keywords(node) if kw.arg == "dir"), None), True)
        elif name in _PY_PATH_OPENING_CTORS:
            writing_default = (
                _open_call_writes(node, mode_index = 1)
                if name == "SoundFile"
                else _ctor_opens_for_write(node)
            )
            add(first, writing_default)
        elif name in _PY_PATH_READ_CALLS:
            start = len(operands)
            add(first, False)
            if is_method:
                add(func.value, False)
            if name in _PY_RECURSIVE_READ_CALLS:
                # A recursive reader rooted at `/` descends the whole host, unlike `ls /`.
                for path, _writing in operands[start:]:
                    if path.rstrip("/\\") == "" or (at_root and path == "."):
                        operands.append((path.rstrip("/\\") + "/**", False))
        else:
            continue
        for position in _PY_PATH_EXTRA_READ_POSITIONS.get(name, ()):
            if position < len(node.args):
                add(node.args[position], False)
        for keyword in _call_keywords(node):
            if keyword.arg in _PY_PATH_KWARGS_BY_CALL.get(name, ()):
                given = [keyword.value]
                if name == "load_dataset":
                    given += container_nodes.get(getattr(keyword.value, "id", ""), ())
                for value in given:
                    for element in _sequence_elements(value, containers):
                        add(element, False)
            elif keyword.arg in _PY_PATH_DEST_KWARGS:
                add(keyword.value, True)
            elif keyword.arg in _PY_PATH_KWARGS:
                add(keyword.value, writing_default)
    if prints and _python_opens_printed(tree, prints, opened, module_aliases):
        operands.append(("/**", False))
    if at_root:
        operands.extend([(_below_root(path), writing) for path, writing in operands])
    operands.extend(_python_directory_change_targets(tree, operands))
    return operands


def _python_followed_operands(tree, *, parents: bool = False) -> "list[tuple[str, bool]]":
    try:
        aliases = _python_path_aliases(tree)
        ctors, joins, _, functions = aliases
        handed, unsure = _path_values.calls_with_values(tree, ctors, joins, functions)
        expanded = ast.Module(body = [tree, *handed]) if handed else tree
        found = _python_path_operands(expanded, aliases, parents = parents)
        if unsure:
            # Which file gets what isn't certain: it asks, but Allow opens none of these for writing.
            unclear = ast.Module(body = [tree, *handed, *unsure])
            every = _python_path_operands(unclear, aliases, parents = parents)
            more = set(every).difference(found)
            found += [(path, False) for path, _writing in sorted(more)]
            if any(writing and _path_needs_approval(path, writing = True) for path, writing in more):
                found.append(("/**", False))
        return found
    except Exception:  # noqa: BLE001
        return _python_path_operands(tree, parents = parents)


def _python_reaches_outside_sandbox(
    tree,
    code = None,
    *,
    parents: bool = False,
) -> bool:
    if isinstance(code, str) and not _ABSOLUTE_HINT_RE.search(code):
        return False
    try:
        operands = _python_followed_operands(tree, parents = parents)
    except Exception:  # noqa: BLE001 - an unexpected AST shape must not crash the classifier
        return False
    return any(_path_needs_approval(path, writing = writing) for path, writing in operands)


def _open_call_writes(node, *, mode_index: int) -> bool:
    """mode_index is 1 for open(file, mode) and 0 for Path(p).open(mode)."""
    if _has_kwarg_splat(node):
        return True
    if any(isinstance(a, ast.Starred) for a in node.args):
        return True
    mode = node.args[mode_index] if len(node.args) > mode_index else None
    for kw in node.keywords or []:
        if kw.arg == "mode":
            mode = kw.value
    if isinstance(mode, ast.Constant) and mode.value is None:
        return False
    return _mode_arg_writes(mode)


# Placed last so `_bind` finds this module complete whichever module is imported first.
from . import tool_path_values as _path_values  # noqa: E402
from . import tools as _tools  # noqa: E402,F401
