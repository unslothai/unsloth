#!/opt/unsloth-venv/bin/python
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-Present the Unsloth team. See /studio/LICENSE.AGPL-3.0

import os, re, sys, tempfile

REAL = {"pip": "/opt/unsloth-venv/bin/pip", "uv": "/opt/unsloth-venv/bin/uv"}
MARKER = os.environ.get("UNSLOTH_NB_TF_MARKER", "/tmp/unsloth_nb/requested_transformers")

# Packages whose swap breaks the tested stack (ABI/CUDA-matched wheels, patched libs).
_KEEP = {
    "torch",
    "torchvision",
    "torchaudio",
    "torchao",
    "torchcodec",
    "triton",
    "triton-rocm",
    "pytorch-triton",
    "xformers",
    "vllm",
    "bitsandbytes",
    "flashinfer",
    "flashinfer-python",
    "unsloth",
    "unsloth-zoo",
    "unsloth_zoo",
    "trl",
    "peft",
    "datasets",
    "accelerate",
    "huggingface-hub",
    "huggingface_hub",
    "tokenizers",
    "safetensors",
}
_KEEP_PREFIX = ("nvidia-", "nvidia_")
_VALUE_FLAGS = {
    "-r",
    "--requirement",
    "--requirements",
    "-c",
    "--constraint",
    "--constraints",
    "-i",
    "--index-url",
    "--extra-index-url",
    "-f",
    "--find-links",
    "--target",
    "-t",
    "--python",
    "-p",
    "--prefix",
    "--index-strategy",
    "--upgrade-strategy",
    "--upgrade-package",
    "-P",
    "--reinstall-package",
    "--no-binary",
    "--only-binary",
    "--platform",
    "--python-version",
    "--abi",
    "--implementation",
    "-e",
    "--editable",
    "--allow-insecure-host",
    "--build-constraints",
    "-b",
    "--cache-dir",
    "--color",
    "--config-file",
    "--config-setting",
    "-C",
    "--config-settings-package",
    "--default-index",
    "--directory",
    "--exclude-newer",
    "--exclude-newer-package",
    "--excludes",
    "--extra",
    "--fork-strategy",
    "--group",
    "--index",
    "--keyring-provider",
    "--link-mode",
    "--no-build-isolation-package",
    "--no-sources-package",
    "--overrides",
    "--prerelease",
    "--project",
    "--python-platform",
    "--refresh-package",
    "--resolution",
    "--torch-backend",
    "--no-editable-package",
    "--upgrade-group",
    "--prerelease-package",
    "--build-constraint",
    "--cert",
    "--client-cert",
    "--config-settings",
    "--exists-action",
    "--log",
    "--progress-bar",
    "--proxy",
    "--report",
    "--resume-retries",
    "--retries",
    "--root",
    "--root-user-action",
    "--src",
    "--timeout",
    "--trusted-host",
    "--use-deprecated",
    "--use-feature",
    "--all-releases",
    "--only-final",
    "--requirements-from-script",
    "--uploaded-prior-to",
    "--output-format",
    "--tls-ca-store",
}
_REQ_FILE_FLAGS = {"-r", "--requirement", "--requirements"}
_CONSTRAINT_FILE_FLAGS = {"-c", "--constraint", "--constraints"}
# a protected editable must drop BOTH flag and value, or a dangling -e eats the next
_EDITABLE_FLAGS = {"-e", "--editable"}
_UPGRADE_PKG_FLAGS = {"-P", "--upgrade-package", "--reinstall-package"}
_ATTACHED_SHORT_FLAGS = {"-r", "-c", "-e", "-P"}
# these rebuild baked deps; the kept target still installs once they are dropped
_REINSTALL_FLAGS = {"--force-reinstall", "--ignore-installed", "-I", "--reinstall", "--exact"}
# Hidden aliases absent from --help; --python-preference is an undocumented uv global.
_ALIAS_VALUE_FLAGS = {
    "--default-timeout",
    "--local-log",
    "--log-file",
    "--pypi-url",
    "--source",
    "--source-dir",
    "--source-directory",
    "--python-preference",
}
_VALUE_FLAGS |= _ALIAS_VALUE_FLAGS

_DROP_VALUE_FLAGS = {"--upgrade-strategy"}

# These are install targets; without them the shim sees none, no-ops and prints "ok".
_TARGET_VALUE_FLAGS = {"--group", "--upgrade-group", "--requirements-from-script"}


_ARCHIVE_EXTS = (".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz", ".tar", ".zip")


def _restore_install_privileges():
    if os.environ.get("UNSLOTH_NB_ROOT_INSTALL") != "1":
        return
    try:
        os.setgid(0)
        os.setuid(0)
    except OSError as exc:
        raise SystemExit(f"unsloth notebook install could not restore root: {exc}") from exc


def _norm_name(name):
    """PEP 503 normalised name; every _KEEP / _KEEP_PREFIX comparison goes through here."""
    return re.sub(r"[-_.]+", "-", name.strip()).lower() or None


def _base_site_packages():
    """Scans must use this, not sys.path, where an active sidecar would report its own transformers."""
    import glob

    venv = os.path.dirname(os.path.dirname(REAL["pip"]))
    found = [
        p
        for p in sorted(glob.glob(os.path.join(venv, "lib", "python*", "site-packages")))
        if os.path.isdir(p)
    ]
    if found:
        return found
    import sysconfig

    purelib = sysconfig.get_paths().get("purelib") or ""
    return [purelib] if purelib and os.path.isdir(purelib) else []


_INSTALLED_NAMES = []


def _installed_names():
    if not _INSTALLED_NAMES:
        try:
            from importlib.metadata import distributions

            scope = _base_site_packages()
            if not scope:
                # Unknown base: _is_installed then assumes baked, the stricter answer.
                raise RuntimeError("base site-packages not found")
            found = set()
            for dist in distributions(path = scope):
                try:
                    n = _norm_name(dist.metadata["Name"] or "")
                except Exception:
                    n = None
                if n:
                    found.add(n)
            _INSTALLED_NAMES.append(found)
        except Exception:
            _INSTALLED_NAMES.append(None)
    return _INSTALLED_NAMES[0]


def _is_protected(name):
    """Protected if installed or if metadata is unreadable; dropping an absent package would report a false success."""
    if name is None:
        return False
    if not (name in _KEEP or name.startswith(_KEEP_PREFIX)):
        return False
    return _is_installed(name)


def _is_installed(name):
    """A failed scan counts as installed, since assuming baked is the safe answer."""
    present = _installed_names()
    return present is None or name in present


def _sdist_name(basename):
    """Split at the first hyphen before a digit so legacy hyphenated names resolve too."""
    low = basename.lower()
    stem = None
    for ext in _ARCHIVE_EXTS:
        if low.endswith(ext):
            stem = basename[: -len(ext)]
            break
    if stem is None:
        return None
    m = re.match(r"^(.+?)-\d", stem)
    return _norm_name(m.group(1) if m else stem)


def _canon(token):
    if token.startswith("-"):
        return None
    # IGNORECASE: URL schemes are case insensitive and pip normalises them.
    _dref = re.match(
        r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*(?:\[[^\]]*\])?\s*@(?:\s|git\+|hg\+|bzr\+|svn\+|[a-z]+://)",
        token,
        re.IGNORECASE,
    )
    if _dref:
        return _norm_name(_dref.group(1))
    if (
        re.match(r"^[a-z]+\+", token, re.IGNORECASE)
        or "://" in token
        or token.startswith((".", "/"))
    ):
        _egg = re.search(r"[#&]egg=([A-Za-z0-9][A-Za-z0-9._-]*)", token)
        if _egg:
            return _norm_name(_egg.group(1))
        _whl = re.search(r"([^/\\#?]+)\.whl(?:[#?]|$)", token)
        if _whl:
            dist = _norm_name(_whl.group(1).split("-", 1)[0])
            if dist:
                return dist
        _arch = _sdist_name(token.split("#", 1)[0].split("?", 1)[0].rstrip("/").rsplit("/", 1)[-1])
        if _arch:
            return _arch
        if re.match(r"^[a-z]+\+", token):
            _rest = token.split("#", 1)[0].split("?", 1)[0]
            # split path from authority first, so an SSH userinfo @ is not the ref
            if "://" in _rest:
                _authority, _slash, _path = _rest.partition("://")[2].partition("/")
                if "@" in _path:
                    _path = _path.rsplit("@", 1)[0]
                _rest = _path if _slash else _authority
            _seg = _rest.rstrip("/").rsplit("/", 1)[-1]
            _seg = _seg.split("@", 1)[0]
            if _seg.endswith(".git"):
                _seg = _seg[:-4]
            _seg = _norm_name(_seg)
            if _seg:
                return _seg
        _local = _local_project_name(token)
        if _local:
            return _local
        return None
    if "/" in token or os.sep in token:
        _local = _local_project_name(token)
        if _local:
            return _local
    if token.lower().endswith(".whl"):
        dist = _norm_name(token.rsplit("/", 1)[-1][:-4].split("-", 1)[0])
        if dist:
            return dist
    _barch = _sdist_name(token.rsplit("/", 1)[-1])
    if _barch:
        return _barch
    name = re.split(r"[<>=!~\[\s;@]", token, maxsplit = 1)[0].strip()
    return _norm_name(name)


def _local_project_name(token):
    # Resolve from uv's --directory, not our cwd, or the project is misclassified as unknown.
    path = _resolve_read_path(token.split("#", 1)[0])
    if not os.path.isdir(path):
        return None
    _pyproject = os.path.join(path, "pyproject.toml")
    if os.path.isfile(_pyproject):
        try:
            import tomllib
            with open(_pyproject, "rb") as f:
                _name = (tomllib.load(f).get("project") or {}).get("name")
            if _name:
                return _norm_name(_name)
        except Exception:
            pass
    _setup_cfg = os.path.join(path, "setup.cfg")
    if os.path.isfile(_setup_cfg):
        try:
            import configparser

            _cp = configparser.ConfigParser()
            _cp.read(_setup_cfg)
            _name = _cp.get("metadata", "name", fallback = None)
            if _name:
                return _norm_name(_name)
        except Exception:
            pass
    if os.path.isfile(os.path.join(path, "setup.py")) or os.path.isfile(_pyproject):
        _base = os.path.basename(os.path.normpath(path))
        return _norm_name(_base)
    return None


def _marker_is_false(token):
    """True when the PEP 508 marker fails here; False on a parse error or without packaging."""
    try:
        from packaging.requirements import Requirement
        req = Requirement(token)
    except Exception:
        return False
    try:
        return req.marker is not None and not req.marker.evaluate()
    except Exception:
        return False


def _version_pin(token):
    if _marker_is_false(token):
        return None
    m = re.search(r"==\s*([0-9][0-9A-Za-z.\-]*)", token)
    return m.group(1) if m else None


# pip expands ${UPPERCASE} refs, so ${PKG}== would slip _KEEP; expand only to classify.
_ENV_REF_RE = re.compile(r"\$\{([A-Z0-9_]+)\}")


def _expand_env_refs(text):
    return _ENV_REF_RE.sub(lambda m: os.environ.get(m.group(1), m.group(0)), text)


_EXTRAS_RE = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)\s*\[(?P<extras>[^\]]+)\]\s*(?P<rest>.*)$"
)


def _extras_only_target(token):
    if "://" in token or token.startswith((".", "/", "-")) or os.sep in token:
        return None
    m = _EXTRAS_RE.match(token.strip())
    if not m:
        return None
    rest = m.group("rest").strip()
    if rest.startswith("@"):
        return None
    out = m.group("name") + "[" + m.group("extras").strip() + "]"
    marker = rest.split(";", 1)
    if len(marker) == 2 and marker[1].strip():
        out += " ; " + marker[1].strip()
    return out


def _classify_flag_target(spec):
    name = _canon(spec)
    if name == "transformers":
        return "drop", _version_pin(spec)
    if _is_protected(name):
        return "drop", None
    return "keep", None


def _parse_flag_line(stripped, flags):
    body, sep, comment = stripped.partition(" #")
    body = body.rstrip()
    comment = ("#" + comment) if sep else None
    for flag in flags:
        if body == flag or body.startswith(flag + " "):
            target = body[len(flag) :].strip()
        elif body.startswith(flag + "="):
            target = body[len(flag) + 1 :].strip()
        elif not flag.startswith("--") and body.startswith(flag) and len(body) > len(flag):
            target = body[len(flag) :].strip()
        else:
            continue
        return flag, (target or None), comment
    return None, None, None


def _rewrite_include(line, stripped, src_dir, depth):
    """Absolutise relative paths: pip resolves them from the file being read, not our /tmp copy."""
    flag, raw_target, comment = _parse_flag_line(
        stripped, ("-r", "--requirement", "-c", "--constraint")
    )
    if not raw_target:
        return line, False, None, []
    target = _expand_env_refs(raw_target)
    newline_char = "\n" if line.endswith("\n") else ""

    def _emit(new_target):
        rebuilt = flag + " " + new_target
        if comment:
            rebuilt += " " + comment
        return rebuilt + newline_char

    if "://" in target:
        return None, True, None, [flag + " " + raw_target]
    abs_target = target if os.path.isabs(target) else os.path.join(src_dir, target)
    if depth < 8:
        f_path, f_rec, f_drp = _filter_requirements_file(abs_target, _depth = depth + 1)
        # a -c include is a constraint, not an install request: no marker
        if flag in _CONSTRAINT_FILE_FLAGS:
            f_rec = None
        if f_path != abs_target:
            return _emit(f_path), True, f_rec, f_drp
    if not os.path.isabs(target):
        return _emit(abs_target), True, None, []
    return line, False, None, []


def _logical_lines(lines):
    """Group physical requirements-file lines into the LOGICAL lines pip parses.

    A trailing backslash continues onto the next line, which is exactly how
    `pip-compile --generate-hashes` / `uv pip compile --generate-hashes` write a
    pinned requirement: `torch==2.11.0 \\` then indented `--hash=...` rows.
    Filtering physical lines dropped only the first row and published the orphaned
    `--hash` rows, which uv rejects outright ("Unexpected '-', expected ... the
    start of a requirement"), killing the whole install."""
    group = []
    for line in lines:
        group.append(line)
        body = line.strip()
        if body.endswith("\\") and not body.startswith("#"):
            continue
        yield group
        group = []
    if group:
        yield group


# Base for relative -r/-c paths of the real tool; None is our cwd (pip), main() sets it for uv.
_WORKING_DIR = None

# For `pip uninstall`, `pkg[extra]` names pkg itself rather than extras to add.
_UNINSTALLING = False


def _uv_working_dir(tool, argv):
    """uv accepts the global --directory in every position, and it overrides UV_WORKING_DIR."""
    if tool != "uv":
        return None
    for n, tok in enumerate(argv):
        if tok == "--directory":
            return argv[n + 1] if n + 1 < len(argv) else None
        if tok.startswith("--directory="):
            return tok[len("--directory=") :] or None
    return os.environ.get("UV_WORKING_DIR") or None


def _resolve_read_path(path):
    """Resolve against the real tool's working dir; using our cwd could forward an unfiltered file."""
    if not _WORKING_DIR or os.path.isabs(path):
        return path
    return os.path.join(_WORKING_DIR, path)


def _filter_requirements_file(path, _depth = 0):
    """Returns (path, transformers pin, dropped)."""
    read_path = _resolve_read_path(path)
    try:
        # utf-8-sig: a BOM would hide a protected pin on line 1.
        with open(read_path, encoding = "utf-8-sig") as f:
            lines = f.readlines()
    except OSError:
        # Forward the caller's unresolved path: uv resolves it, pip has no working dir.
        return path, None, []
    src_dir = os.path.dirname(os.path.abspath(read_path))
    out, dropped, recorded, changed = [], [], None, False
    for group in _logical_lines(lines):
        line = group[0]
        stripped = " ".join(part.strip().rstrip("\\").strip() for part in group).strip()
        if not stripped or stripped.startswith("#"):
            out.extend(group)
            continue
        if stripped.startswith("-"):
            e_flag, e_target, _e_comment = _parse_flag_line(stripped, ("-e", "--editable"))
            if e_target is not None:
                _action, _ver = _classify_flag_target(_expand_env_refs(e_target))
                if _action == "drop":
                    if _ver and not recorded:
                        recorded = _ver
                    dropped.append(e_flag + " " + e_target)
                    changed = True
                    continue
                out.extend(group)
                continue
            if len(group) > 1:
                out.extend(group)
                continue
            new_line, rewrote, inc_rec, inc_drp = _rewrite_include(line, stripped, src_dir, _depth)
            if new_line is not None:
                out.append(new_line)
            if rewrote:
                changed = True
            if inc_rec and not recorded:
                recorded = inc_rec
            dropped.extend(inc_drp)
            continue
        spec = stripped.split(" #", 1)[0].strip()
        report = spec.split(" --", 1)[0].strip()
        classified = _expand_env_refs(spec)
        name = _canon(classified)
        if name is None:
            out.extend(group)
            continue
        if name == "transformers":
            v = _version_pin(classified)
            if v and not recorded:
                recorded = v
            # Extras of the baked transformers are additive; only the pin is stripped.
            extras = (
                _extras_only_target(spec)
                if _is_installed("transformers") and not _UNINSTALLING
                else None
            )
            if extras is not None:
                out.append(extras + ("\n" if group[-1].endswith("\n") else ""))
                changed = True
                continue
            dropped.append(report)
            changed = True
            continue
        if _is_protected(name):
            extras = None if _UNINSTALLING else _extras_only_target(spec)
            if extras is not None:
                out.append(extras + ("\n" if group[-1].endswith("\n") else ""))
                changed = True
                continue
            dropped.append(report)
            changed = True
            continue
        out.extend(group)
    if not changed:
        return path, None, []
    try:
        fd, tmp = tempfile.mkstemp(prefix = "unsloth-nb-req-", suffix = ".txt")
        with os.fdopen(fd, "w", encoding = "utf-8") as f:
            f.writelines(out)
    except OSError as exc:
        # fail CLOSED: forwarding the original hands pip the specs we must filter
        raise SystemExit(
            f"[unsloth-nb] could not write a filtered copy of {path} ({exc}); "
            "refusing to forward a requirements file that pins protected packages."
        )
    return tmp, recorded, dropped


def _protected_constraints_file():
    """None means nothing to pin; a failed scan aborts, but a single unreadable dist is only skipped."""
    try:
        from importlib.metadata import distributions

        scope = _base_site_packages()
        if not scope:
            raise RuntimeError(f"could not locate the site-packages of {REAL['pip']}")
        # Scoped, not a bare distributions(): an active sidecar is ahead on PYTHONPATH.
        dists = list(distributions(path = scope))
    except Exception as exc:
        raise SystemExit(
            f"[unsloth-nb] could not enumerate installed packages ({exc}); refusing to "
            "install without the constraints that hold the baked stack in place."
        )
    pins = {}
    for dist in dists:
        try:
            raw = (dist.metadata["Name"] or "").strip()
            version = dist.version
        except Exception:
            continue
        name = _norm_name(raw)
        if not name or not version or name in pins:
            continue
        if name == "transformers" or name in _KEEP or name.startswith(_KEEP_PREFIX):
            pins[name] = f"{raw}=={version}"
    if not pins:
        return None
    try:
        fd, tmp = tempfile.mkstemp(prefix = "unsloth-nb-protected-", suffix = ".txt")
        with os.fdopen(fd, "w", encoding = "utf-8") as f:
            f.write("\n".join(pins[name] for name in sorted(pins)) + "\n")
    except OSError as exc:
        raise SystemExit(
            f"[unsloth-nb] could not write the protected constraints file ({exc}); "
            "refusing to install without the pins that hold the baked stack in place."
        )
    return tmp


def _selfcheck_value_flags():
    """Build-time check: an unclassified value flag would make the scanner take its value as a target."""
    import subprocess

    known = _VALUE_FLAGS | _DROP_VALUE_FLAGS
    missing = {}

    probe = (
        "from pip._internal.commands import create_command\n"
        "v=set()\n"
        "for o in create_command('install').parser.option_list_all:\n"
        "    if o.takes_value(): v.update(o._long_opts); v.update(o._short_opts)\n"
        "print('\\n'.join(sorted(v)))\n"
    )
    try:
        out = subprocess.run(
            [os.path.join(os.path.dirname(REAL["pip"]), "python"), "-c", probe],
            capture_output = True,
            text = True,
        )
        if out.returncode != 0 or not out.stdout.strip():
            raise OSError(out.stderr.strip()[:200] or "no output")
        gap = {f for f in out.stdout.split() if f.startswith("-")} - known
        if gap:
            missing["pip"] = sorted(gap)
    except OSError as exc:
        print(
            f"[unsloth-nb] could not introspect pip's option table ({exc}); refusing to "
            "certify the value-flag list from --help alone, which cannot see aliases.",
            file = sys.stderr,
        )
        sys.exit(1)

    seen_uv = False
    for cmd in (
        [REAL["uv"], "--help"],
        [REAL["uv"], "pip", "--help"],
        [REAL["uv"], "pip", "install", "--help"],
    ):
        try:
            out = subprocess.run(cmd, capture_output = True, text = True).stdout
        except OSError:
            continue
        seen_uv = True
        flags = set()
        for m in re.finditer(r"^\s+(-\w)?,?\s*(--[\w-]+)[= ]<", out, re.M):
            if m.group(1):
                flags.add(m.group(1))
            flags.add(m.group(2))
        for m in re.finditer(r"^\s+(-\w) <", out, re.M):
            flags.add(m.group(1))
        gap = flags - known
        if gap:
            missing.setdefault("uv", []).extend(sorted(gap))
    if not seen_uv:
        print("[unsloth-nb] could not run uv to check its flags", file = sys.stderr)
        sys.exit(1)

    # Undocumented uv global aliases; verify each still takes a value so the list rots loudly.
    for flag in sorted(_ALIAS_VALUE_FLAGS):
        if flag == "--python-preference":
            r = subprocess.run(
                [REAL["uv"], flag, "system", "pip", "install", "--help"],
                capture_output = True,
                text = True,
            )
            if r.returncode != 0:
                print(
                    f"[unsloth-nb] uv no longer accepts `{flag} <value>`; the entry in "
                    "_ALIAS_VALUE_FLAGS is stale and may now swallow an install target.",
                    file = sys.stderr,
                )
                sys.exit(1)

    if missing:
        print(f"[unsloth-nb] value flags missing from _VALUE_FLAGS: {missing}", file = sys.stderr)
        sys.exit(1)
    print("[unsloth-nb] value-flag selfcheck OK")
    sys.exit(0)


def _expand_short_clusters(argv):
    """Split `-qr reqs.txt` into `-q -r reqs.txt`; an unsplit cluster would bypass filtering."""
    shorts = {f for f in _VALUE_FLAGS if len(f) == 2 and f[0] == "-" and f[1] != "-"}
    shorts |= _ATTACHED_SHORT_FLAGS
    out = []
    for tok in argv:
        if len(tok) <= 2 or tok[0] != "-" or tok[1] == "-" or tok in _VALUE_FLAGS:
            out.append(tok)
            continue
        i = 1
        while i < len(tok):
            flag = "-" + tok[i]
            rest = tok[i + 1 :]
            if flag in shorts:
                out.append(flag + rest)
                break
            out.append(flag)
            i += 1
        else:
            continue
    return out


def _install_index(tool, argv):
    """Match the command path by position: `uv tool install`/`uv python install` must not be filtered."""
    return _subcommand_index(tool, argv, "install")


def _subcommand_index(tool, argv, sub):
    expect = [sub] if tool == "pip" else ["pip", sub]
    got = _positionals(argv)
    if len(got) < len(expect):
        return None
    for (idx, tok), want in zip(got, expect):
        if tok != want:
            return None
    return got[len(expect) - 1][0]


def _uninstall_file(path, dropped):
    """None when nothing is left: pip errors on an empty file."""
    filtered, _, drp = _filter_requirements_file(path)
    dropped.extend(drp)
    if filtered == path:
        return filtered
    with open(filtered, encoding = "utf-8") as f:
        if any(ln.strip() and not ln.strip().startswith("#") for ln in f):
            return filtered
    return None


def _uninstall(tool, argv, i):
    global _UNINSTALLING
    _UNINSTALLING = True
    head, tail = argv[: i + 1], _expand_short_clusters(argv[i + 1 :])
    child_env = None
    if tool == "pip":
        env_tail = [x for val in os.environ.get("PIP_REQUIREMENT", "").split() for x in ("-r", val)]
        if env_tail:
            tail = env_tail + tail
            child_env = {k: v for k, v in os.environ.items() if k != "PIP_REQUIREMENT"}
    keep, dropped = [], []
    has_target = False
    pending = None
    for tok in tail:
        if pending is not None:
            if pending in _REQ_FILE_FLAGS:
                tok = _uninstall_file(tok, dropped)
                if tok is not None:
                    keep += [pending, tok]
                    has_target = True
            else:
                keep += [pending, tok]
            pending = None
            continue
        if tok.startswith("--") and "=" in tok:
            flag, _, val = tok.partition("=")
            if flag in _REQ_FILE_FLAGS:
                filtered = _uninstall_file(val, dropped)
                if filtered is not None:
                    keep.append(flag + "=" + filtered)
                    has_target = True
                continue
            keep.append(tok)
            continue
        if len(tok) > 2 and tok[:2] in _REQ_FILE_FLAGS:
            filtered = _uninstall_file(tok[2:], dropped)
            if filtered is not None:
                keep += [tok[:2], filtered]
                has_target = True
            continue
        if tok in _VALUE_FLAGS:
            pending = tok
            continue
        if tok.startswith("-"):
            keep.append(tok)
            continue
        name = _canon(tok)
        if _is_protected(name) or (name == "transformers" and _is_installed(name)):
            dropped.append(tok)
            continue
        keep.append(tok)
        has_target = True
    if dropped:
        print("[unsloth-nb] kept baked versions, skipped: " + " ".join(dropped))
    if not has_target and dropped:
        print("[unsloth-nb] nothing to uninstall after keeping the baked stack; ok.")
        return
    cmd = [REAL[tool]] + head + keep
    sys.stdout.flush()
    if child_env is not None:
        os.execve(REAL[tool], cmd, child_env)
    os.execv(REAL[tool], cmd)


def _positionals(argv):
    out = []
    skip = False
    for i, tok in enumerate(argv):
        if skip:
            skip = False
            continue
        if tok.startswith("-"):
            if "=" not in tok and tok in _VALUE_FLAGS:
                skip = True
            continue
        out.append((i, tok))
    return out


def _is_uv_pip_sync(argv):
    """uv pip sync is unfilterable: it removes unlisted packages; --constraint never stops that"""
    return [tok for _, tok in _positionals(argv)][:2] == ["pip", "sync"]


_DEST_DIR_FLAGS = {"--target", "-t", "--prefix"}
# --root is a relocation prefix, not a destination: `--root /` still writes the venv.
_DEST_ROOT_FLAGS = {"--root"}
_DEST_PYTHON_FLAGS = {"--python", "-p"}
# --group (PEP 735) and --requirements-from-script (PEP 723) supply targets the shim cannot read.
_UNINSPECTABLE_TARGET_FLAGS = {"--group", "--requirements-from-script"}
_PIP_TARGET_ENV = {"PIP_REQUIREMENT": "-r", "PIP_EDITABLE": "-e"}
_DEST_DIR_ENV = {"pip": ("PIP_TARGET", "PIP_PREFIX"), "uv": ()}
_DEST_ROOT_ENV = {"pip": ("PIP_ROOT",), "uv": ()}
_DEST_PYTHON_ENV = {"pip": ("PIP_PYTHON",), "uv": ("UV_PYTHON",)}


def _flag_values(argv, flags):
    out, want = [], False
    for tok in argv:
        if want:
            out.append(tok)
            want = False
            continue
        if tok in flags:
            want = True
            continue
        for f in flags:
            if tok.startswith(f + "="):
                out.append(tok[len(f) + 1 :])
                break
            if len(f) == 2 and f[0] == "-" and f[1] != "-" and tok.startswith(f) and len(tok) > 2:
                out.append(tok[2:])
                break
    return [v for v in out if v]


def _base_venv_root():
    return os.path.realpath(os.path.dirname(os.path.dirname(REAL["pip"])))


def _relocated_under_root(root, path):
    """pip keeps the whole absolute path beneath --root, so `--root /` yields `path` itself."""
    _drive, rest = os.path.splitdrive(path)
    return os.path.join(root, rest.lstrip(os.sep))


def _inside_base_venv(path):
    root = _base_venv_root()
    resolved = os.path.realpath(path)
    return resolved == root or resolved.startswith(root + os.sep)


def _installs_elsewhere(tool, argv):
    """True only for a destination resolved outside the baked venv; a bare `--python 3.12` stays protected."""
    # pip uninstall lacks --target/--prefix/--root; their env vars leave it on the baked venv.
    dest_env = not (tool == "pip" and _subcommand_index(tool, argv, "uninstall") is not None)
    dirs = _flag_values(argv, _DEST_DIR_FLAGS)
    dirs += [os.environ[v] for v in _DEST_DIR_ENV[tool] if dest_env and os.environ.get(v)]
    roots = _flag_values(argv, _DEST_ROOT_FLAGS)
    roots += [os.environ[v] for v in _DEST_ROOT_ENV[tool] if dest_env and os.environ.get(v)]
    dirs += [_relocated_under_root(r, _base_venv_root()) for r in roots]
    if any(not _inside_base_venv(d) for d in dirs):
        return True
    pythons = _flag_values(argv, _DEST_PYTHON_FLAGS)
    pythons += [os.environ[v] for v in _DEST_PYTHON_ENV[tool] if os.environ.get(v)]
    return any((os.path.isabs(p) or os.sep in p) and not _inside_base_venv(p) for p in pythons)


def main():
    tool = "uv" if os.path.basename(sys.argv[0]).startswith("uv") else "pip"
    argv = sys.argv[1:]

    if argv[:1] == ["--unsloth-selfcheck-value-flags"]:
        _selfcheck_value_flags()

    _restore_install_privileges()

    if os.environ.get("UNSLOTH_NB_SHIM") != "1":
        os.execv(REAL[tool], [REAL[tool]] + argv)
        return

    # Runs before the sync refusal: syncing another environment cannot strip the baked stack.
    if _installs_elsewhere(tool, argv):
        os.execv(REAL[tool], [REAL[tool]] + argv)
        return

    if tool == "uv" and _is_uv_pip_sync(argv):
        raise SystemExit(
            "[unsloth-nb] refusing `uv pip sync`: it UNINSTALLS every package missing "
            "from the requirements file, which would strip the baked torch/CUDA stack "
            "this image is built on, and no --constraint can prevent a removal. Use "
            "`uv pip install -r <file>`, which adds without removing."
        )

    global _WORKING_DIR
    _wd = _uv_working_dir(tool, argv)
    _WORKING_DIR = os.path.abspath(_wd) if _wd else None

    i = _subcommand_index(tool, argv, "uninstall")
    if i is not None:
        _uninstall(tool, argv, i)
        return

    i = _install_index(tool, argv)
    if i is None:
        os.execv(REAL[tool], [REAL[tool]] + argv)
        return

    if _flag_values(argv, _UNINSPECTABLE_TARGET_FLAGS):
        raise SystemExit(
            "[unsloth-nb] refusing an install whose targets this shim cannot read: "
            + " ".join(sorted(_UNINSPECTABLE_TARGET_FLAGS))
            + ". A dependency group or a PEP 723 script block supplies package "
            "specifications the same way a requirements file does, but they live "
            "inside a pyproject.toml table or a script header rather than a plain "
            "list, so they are forwarded uninspected: a same-version local path or "
            "sdist naming a baked package resolves cleanly against the injected "
            "constraints and replaces the stack this image is built on. Pass the "
            "same requirements with `-r <file>`, which IS filtered."
        )

    # Fold PIP_REQUIREMENT etc. into argv so they are filtered, and clear them from the child's environment.
    env_tail = []
    child_env = None
    if tool == "pip":
        for _var, _flag in _PIP_TARGET_ENV.items():
            for _val in os.environ.get(_var, "").split():
                env_tail += [_flag, _val]
        if env_tail:
            child_env = {k: v for k, v in os.environ.items() if k not in _PIP_TARGET_ENV}

    head, tail = argv[: i + 1], env_tail + _expand_short_clusters(argv[i + 1 :])
    keep_args, dropped, recorded = [], [], None
    extras_only = []
    has_target = False
    skip_next = False
    prev_flag = None
    for tok in tail:
        if skip_next:
            if prev_flag in _REQ_FILE_FLAGS or prev_flag in _CONSTRAINT_FILE_FLAGS:
                if "://" in tok:
                    if keep_args and keep_args[-1] == prev_flag:
                        keep_args.pop()
                    dropped.append(prev_flag + " " + tok)
                elif prev_flag in _REQ_FILE_FLAGS:
                    _req_path, _req_rec, _req_drp = _filter_requirements_file(tok)
                    keep_args.append(_req_path)
                    has_target = True
                    if _req_rec and not recorded:
                        recorded = _req_rec
                    dropped.extend(_req_drp)
                else:
                    _c_path, _c_rec, _c_drp = _filter_requirements_file(tok)
                    keep_args.append(_c_path)
                    dropped.extend(_c_drp)
            elif prev_flag in _DROP_VALUE_FLAGS:
                if keep_args and keep_args[-1] == prev_flag:
                    keep_args.pop()
                dropped.append(prev_flag + " " + tok)
            elif prev_flag in _EDITABLE_FLAGS or prev_flag in _UPGRADE_PKG_FLAGS:
                _action, _ver = _classify_flag_target(tok)
                if _action == "drop":
                    if _ver and not recorded:
                        recorded = _ver
                    dropped.append(prev_flag + " " + tok)
                else:
                    keep_args.append(prev_flag)
                    keep_args.append(tok)
                    if prev_flag in _EDITABLE_FLAGS:
                        has_target = True
            else:
                keep_args.append(tok)
                if prev_flag in _TARGET_VALUE_FLAGS:
                    has_target = True
            skip_next = False
            prev_flag = None
            continue
        if tok.startswith("--") and "=" in tok:
            _flag, _, _val = tok.partition("=")
            if _flag in _VALUE_FLAGS:
                if (_flag in _REQ_FILE_FLAGS or _flag in _CONSTRAINT_FILE_FLAGS) and "://" in _val:
                    dropped.append(tok)
                elif _flag in _REQ_FILE_FLAGS:
                    _req_path, _req_rec, _req_drp = _filter_requirements_file(_val)
                    keep_args.append(_flag + "=" + _req_path)
                    has_target = True
                    if _req_rec and not recorded:
                        recorded = _req_rec
                    dropped.extend(_req_drp)
                elif _flag in _DROP_VALUE_FLAGS:
                    dropped.append(tok)
                elif _flag in _CONSTRAINT_FILE_FLAGS:
                    _c_path, _c_rec, _c_drp = _filter_requirements_file(_val)
                    keep_args.append(_flag + "=" + _c_path)
                    dropped.extend(_c_drp)
                elif _flag in _EDITABLE_FLAGS or _flag in _UPGRADE_PKG_FLAGS:
                    _action, _ver = _classify_flag_target(_val)
                    if _action == "drop":
                        if _ver and not recorded:
                            recorded = _ver
                        dropped.append(tok)
                    else:
                        keep_args.append(tok)
                        if _flag in _EDITABLE_FLAGS:
                            has_target = True
                else:
                    keep_args.append(tok)
                    if _flag in _TARGET_VALUE_FLAGS:
                        has_target = True
                continue
        if len(tok) > 2 and tok[0] == "-" and tok[1] != "-" and tok[:2] in _ATTACHED_SHORT_FLAGS:
            _sflag, _sval = tok[:2], tok[2:]
            if (_sflag in _REQ_FILE_FLAGS or _sflag in _CONSTRAINT_FILE_FLAGS) and "://" in _sval:
                dropped.append(_sflag + " " + _sval)
            elif _sflag in _REQ_FILE_FLAGS:
                _req_path, _req_rec, _req_drp = _filter_requirements_file(_sval)
                keep_args.append(_sflag)
                keep_args.append(_req_path)
                has_target = True
                if _req_rec and not recorded:
                    recorded = _req_rec
                dropped.extend(_req_drp)
            elif _sflag in _CONSTRAINT_FILE_FLAGS:
                _c_path, _c_rec, _c_drp = _filter_requirements_file(_sval)
                keep_args.append(_sflag)
                keep_args.append(_c_path)
                dropped.extend(_c_drp)
            else:
                _action, _ver = _classify_flag_target(_sval)
                if _action == "drop":
                    if _ver and not recorded:
                        recorded = _ver
                    dropped.append(_sflag + " " + _sval)
                else:
                    keep_args.append(_sflag)
                    keep_args.append(_sval)
                    if _sflag in _EDITABLE_FLAGS:
                        has_target = True
            continue
        if tok in _REINSTALL_FLAGS:
            dropped.append(tok)
            continue
        if tok in _VALUE_FLAGS:
            if tok not in _EDITABLE_FLAGS and tok not in _UPGRADE_PKG_FLAGS:
                keep_args.append(tok)
            skip_next = True
            prev_flag = tok
            continue
        name = _canon(tok)
        if name is None:
            keep_args.append(tok)
            if not tok.startswith("-"):
                has_target = True
            continue
        if name == "transformers":
            v = _version_pin(tok)
            if v:
                recorded = v
            extras = _extras_only_target(tok) if _is_installed("transformers") else None
            if extras is not None:
                keep_args.append(extras)
                extras_only.append(extras)
                has_target = True
                continue
            dropped.append(tok)
            continue
        if _is_protected(name):
            extras = _extras_only_target(tok)
            if extras is not None:
                keep_args.append(extras)
                extras_only.append(extras)
                has_target = True
                continue
            dropped.append(tok)
            continue
        keep_args.append(tok)
        has_target = True

    if extras_only:
        print("[unsloth-nb] kept baked versions, adding extras only: " + " ".join(extras_only))
    if recorded:
        try:
            parent = os.path.dirname(MARKER)
            if parent:  # "" for a bare relative MARKER, and makedirs("") raises
                os.makedirs(parent, exist_ok = True)
            with open(MARKER, "w") as f:
                f.write(recorded)
        except OSError as exc:
            print(
                f"[unsloth-nb] WARNING: could not record the requested "
                f"transformers=={recorded} at {MARKER} ({exc}); the sidecar will NOT "
                f"activate and the model cells will use the baked transformers.",
                file = sys.stderr,
            )
        else:
            print(
                f"[unsloth-nb] notebook requested transformers=={recorded}; will "
                f"activate its sidecar for the model cells (base stack kept)."
            )
    if dropped:
        print("[unsloth-nb] kept baked versions, skipped: " + " ".join(dropped))

    if not has_target:
        print("[unsloth-nb] nothing to install after keeping the baked stack; ok.")
        return
    constraints = _protected_constraints_file()
    if constraints:
        # `--` ends option parsing for both real tools, so the pair must go first
        try:
            _eoo = keep_args.index("--")
        except ValueError:
            keep_args += ["--constraint", constraints]
        else:
            keep_args[_eoo:_eoo] = ["--constraint", constraints]
    cmd = [REAL[tool]] + head + keep_args
    sys.stdout.flush()
    if child_env is not None:
        os.execve(REAL[tool], cmd, child_env)
    os.execv(REAL[tool], cmd)


if __name__ == "__main__":
    main()
