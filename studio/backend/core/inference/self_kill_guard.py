# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Refuses tool commands that would also end Studio itself (#20495), in every mode including full access."""

from __future__ import annotations

import ast
import fnmatch
import os
import re
import shlex
import sys
from dataclasses import dataclass

_KILLERS = frozenset(
    {"taskkill", "tskill", "kill", "pkill", "killall", "stop-process", "spps", "wmic"}
)
_SEPARATORS = frozenset({";", "&", "&&", "|", "||", "(", ")", ";;", "|&"})
_MAX_DEPTH = 3
_PIPELINE_TOKENS = frozenset({"|", "|&", "(", ")"})
_PAYLOAD_FLAGS = frozenset({"-c", "/c", "/k", "-lc", "-ic", "-ec", "-command", "-cmd"})
_ASSIGNMENT_RE = re.compile(r"[A-Za-z_]\w*=")
# Words that run the command after them (with their options in between), shell keywords included.
_WRAPPERS = frozenset(
    {
        "sudo",
        "doas",
        "xargs",
        "env",
        "nohup",
        "exec",
        "command",
        "builtin",
        "time",
        "nice",
        "ionice",
        "timeout",
        "setsid",
        "stdbuf",
        "taskset",
        "chrt",
        "watch",
        "start",
        "call",
        "cmd",
        "bash",
        "sh",
        "zsh",
        "dash",
        "powershell",
        "pwsh",
        "wsl",
        "{",
        "!",
        "if",
        "then",
        "elif",
        "else",
        "do",
        "while",
        "until",
    }
)
_INTERPRETERS = frozenset({"bash", "sh", "zsh", "dash", "cmd", "powershell", "pwsh", "wsl", "py"})
# Counts, durations, priorities and cpu masks between a wrapper and its command.
_NUMERIC_RE = re.compile(r"(0x[0-9a-f]+|[0-9][0-9.,:-]*[smhd]?)", re.IGNORECASE)
_WRAPPER_VALUE_OPTIONS = {
    "sudo": ("-u", "-g", "-c", "-d", "-h", "-p", "-r", "-t", "-u"),
    "doas": ("-u", "-c"),
    "xargs": ("-n", "-l", "-p", "-s", "-d", "-e", "-i", "-a"),
    "nice": ("-n",),
    "ionice": ("-c", "-n", "-p"),
    "timeout": ("-s", "-k", "--signal", "--kill-after"),
    "env": ("-u", "-c", "-s", "--unset", "--chdir"),
    "watch": ("-n", "-d", "--interval"),
    "taskset": ("-c",),
    "powershell": ("-executionpolicy", "-ep", "-windowstyle", "-w", "-file", "-f"),
    "pwsh": ("-executionpolicy", "-ep", "-windowstyle", "-w", "-file", "-f"),
    "wsl": ("-d", "-u", "--distribution", "--user", "--cd"),
}
_PAYLOAD_WORDS = frozenset({"eval", "invoke-expression", "iex", "powershell", "pwsh"})
# Python calls that hand a string or argv to the OS.
_PY_EXEC_CALLS = frozenset(
    {
        "system",
        "popen",
        "run",
        "call",
        "check_call",
        "check_output",
        "Popen",
        "getoutput",
        "getstatusoutput",
        "create_subprocess_shell",
        "create_subprocess_exec",
        "startfile",
    }
)


@dataclass(frozen = True)
class Protected:
    pids: frozenset
    pgid: "int | None"
    names: tuple
    cmdlines: tuple


_protected_cache: "Protected | None" = None


def protected() -> Protected:
    global _protected_cache
    if _protected_cache is None:
        _protected_cache = _discover()
    return _protected_cache


def _discover() -> Protected:
    pids = {os.getpid()}
    names = {os.path.basename(sys.executable).lower()}
    cmdlines = []
    try:
        import psutil

        me = psutil.Process()
        chain = [me]
        try:
            chain += me.parents()
        except psutil.Error:
            pass
        for index, proc in enumerate(chain):
            pids.add(proc.pid)
            try:
                name = proc.name().lower()
            except psutil.Error:
                continue
            # Parent launchers (venv python stub, unsloth.exe) die with the server, so protect them too.
            if index == 0 or "python" in name or "unsloth" in name:
                names.add(name)
                try:
                    cmdlines.append(" ".join(proc.cmdline()))
                except psutil.Error:
                    pass
    except Exception:
        pass
    pgid = None
    if hasattr(os, "getpgid"):
        try:
            pgid = os.getpgid(0)
        except OSError:
            pass
    return Protected(frozenset(pids), pgid, tuple(sorted(names)), tuple(cmdlines))


def _bare(name: str) -> str:
    name = name.lower()
    return name[:-4] if name.endswith(".exe") else name


def _image_hits(pattern: str, prot: Protected) -> bool:
    pattern = pattern.strip("'\"").lower()
    if not pattern:
        return False
    return any(
        fnmatch.fnmatchcase(candidate, pattern)
        for name in prot.names
        for candidate in (name, _bare(name))
    )


def _regex_hits(
    pattern: str,
    prot: Protected,
    full: bool,
    exact: bool,
    names: bool = True,
) -> bool:
    targets = ([_bare(name) for name in prot.names] if names else []) + (
        list(prot.cmdlines) if full else []
    )
    try:
        regex = re.compile(pattern, re.IGNORECASE)
    except re.error:
        return any(pattern.lower() in t.lower() for t in targets)
    match = regex.fullmatch if exact else regex.search
    return any(match(t) for t in targets)


def _pid_hits(
    text: str,
    prot: Protected,
    group_ok: bool = False,
) -> bool:
    for part in text.strip("'\"").split(","):
        try:
            pid = int(part)
        except ValueError:
            continue
        if pid in prot.pids or pid == -1:
            return True
        if group_ok and pid < -1 and (-pid in prot.pids or -pid == prot.pgid):
            return True
    return False


def _flag(arg: str) -> str:
    return arg.lower().lstrip("/-") if arg[:1] in "/-" else ""


# Filters on these fields name a window or module, which the server never matches.
_TASKKILL_NARROW_FIELDS = frozenset({"windowtitle", "services", "modules"})


def _filter_admits_studio(text: str, prot) -> bool:
    found = re.fullmatch(r"\s*(\w+)\s+(eq|ne|gt|lt|ge|le)\s+(.+?)\s*", text, re.IGNORECASE)
    if not found:
        return True
    field, op, operand = (g.lower() for g in found.groups())
    if field == "imagename" and op in ("eq", "ne"):
        return _image_hits(operand, prot) == (op == "eq")
    if field == "pid" and op == "eq":
        return _pid_hits(operand, prot)
    return not (op == "eq" and field in _TASKKILL_NARROW_FIELDS)


def _taskkill(args, prot) -> bool:
    """/IM and /PID select (a union), every /FI then narrows; no selector means every task."""
    selected = any_selector = any_filter = False
    admitted = True
    for i, arg in enumerate(args[:-1]):
        flag, value = _flag(arg), args[i + 1].strip("'\"")
        if flag in ("im", "pid"):
            any_selector = True
            hit = _image_hits(value, prot) if flag == "im" else _pid_hits(value, prot)
            selected = selected or hit
        elif flag == "fi":
            any_filter = True
            admitted = admitted and _filter_admits_studio(value, prot)
    return admitted and (selected or (any_filter and not any_selector))


def _tskill(args, prot) -> bool:
    operands = [a for a in args if a[:1] not in "/-"]
    return bool(operands) and (_pid_hits(operands[0], prot) or _image_hits(operands[0], prot))


def _powershell_stop(args, prot) -> bool:
    mode = "id"
    for arg in args:
        low = arg.lower()
        if low.startswith("-") and not low[1:2].isdigit():
            is_name = low == "-processname" or (len(low) > 2 and "-name".startswith(low))
            mode = "name" if is_name else "id"
            continue
        for value in arg.split(","):
            if _image_hits(value, prot) if mode == "name" else _pid_hits(value, prot):
                return True
    return False


def _kill(args, prot) -> bool:
    if any(a.lower() in ("-name", "-processname", "-id") for a in args):
        return _powershell_stop(args, prot)
    operands, options_done, takes_signal = [], False, False
    for arg in args:
        if takes_signal:
            takes_signal = False
            if arg == "0":
                return False
            continue
        if not options_done and arg == "--":
            options_done = True
        elif not options_done and arg.startswith("-") and not operands:
            if arg in ("-s", "-n"):
                takes_signal = True
            elif arg not in ("-f", "-W", "-l", "-L"):
                # Signal 0 only probes existence; otherwise the next -N is a pid or group.
                if arg == "-0":
                    return False
                options_done = True
        else:
            operands.append(arg)
    return any(_pid_hits(op, prot, group_ok = True) for op in operands)


_PKILL_VALUE_OPTIONS = frozenset(
    {
        "-u",
        "-U",
        "-g",
        "-G",
        "-P",
        "-s",
        "-t",
        "-F",
        "--euid",
        "--uid",
        "--group",
        "--pgroup",
        "--parent",
        "--session",
        "--terminal",
        "--pidfile",
        "--signal",
        "--ns",
        "--nslist",
        "--runstates",
        "--env",
        "--cgroup",
    }
)


def _pgrep_like(args, prot) -> bool:
    full = exact = False
    skip, pattern = None, None
    for arg in args:
        if skip:
            # -P keeps only children of the listed parents; Studio is the child of an ancestor only.
            if skip in ("-P", "--parent") and not _pid_hits(arg, prot):
                return False
            # Signal 0 only tests that the processes exist.
            if skip == "--signal" and arg == "0":
                return False
            skip = None
        elif arg in _PKILL_VALUE_OPTIONS:
            skip = arg
        elif arg in ("-0", "--signal=0"):
            return False
        elif arg == "--full":
            full = True
        elif arg == "--exact":
            exact = True
        elif arg.startswith("-") and len(arg) > 1:
            letters = arg[1:]
            if letters.isalpha() and letters.islower():
                full = full or "f" in letters
                exact = exact or "x" in letters
        elif pattern is None:
            pattern = arg.strip("'\"")
    # -f matches the command line alone; names stand in only when no command line was readable.
    names = not full or not prot.cmdlines
    return pattern is not None and _regex_hits(pattern, prot, full, exact, names)


def _killall(args, prot) -> bool:
    regex, skip = False, False
    names = []
    for arg in args:
        if skip:
            skip = False
            continue
        if arg in ("-s", "--signal", "-u", "--user", "-o", "--older-than", "-y", "--younger-than"):
            skip = True
        elif arg in ("-r", "--regexp"):
            regex = True
        elif not arg.startswith("-"):
            names.append(arg)
    return any(_regex_hits(n, prot, False, True) if regex else _image_hits(n, prot) for n in names)


def _wmic(args, prot) -> bool:
    text = " ".join(args)
    if not re.search(r"\b(delete|terminate)\b", text, re.IGNORECASE):
        return False
    for name in re.findall(r"\bname\s*=\s*['\"]?([^'\"\s)]+)", text, re.IGNORECASE):
        if _image_hits(name, prot):
            return True
    for pid in re.findall(r"\bprocessid\s*=\s*['\"]?(\d+)", text, re.IGNORECASE):
        if _pid_hits(pid, prot):
            return True
    for like in re.findall(r"\bcommandline\s+like\s+['\"]([^'\"]+)['\"]", text, re.IGNORECASE):
        pattern = like.lower().replace("%", "*").replace("_", "?")
        if any(fnmatch.fnmatchcase(c.lower(), pattern) for c in prot.cmdlines):
            return True
    return False


_HANDLERS = {
    "taskkill": _taskkill,
    "tskill": _tskill,
    "kill": _kill,
    "pkill": _pgrep_like,
    "killall": _killall,
    "stop-process": _powershell_stop,
    "spps": _powershell_stop,
    "wmic": _wmic,
}


def _word(token: str) -> str:
    token = token.strip("`$({\"'").rstrip("`)}\"'")
    token = re.split(r"[\\/]", token)[-1].lower()
    return token[:-4] if token.endswith(".exe") else token


def _tokenizations(text: str):
    flat = text.replace("\r\n", ";").replace("\n", ";").replace("\r", ";")
    for posix in (True, False):
        try:
            lexer = shlex.shlex(flat, posix = posix, punctuation_chars = ";&|()")
            lexer.whitespace_split = True
            # A `#` comment ends at a newline, which became `;` above: keep the next line.
            lexer.commenters = ""
            tokens = list(lexer)
        except ValueError:
            tokens = flat.split()
        if not posix:
            tokens = [
                t[1:-1] if len(t) > 1 and t[0] == t[-1] and t[0] in "'\"" else t for t in tokens
            ]
        yield tokens


def _args_after(tokens, start):
    end = start
    while end < len(tokens) and tokens[end] not in _SEPARATORS:
        end += 1
    return [t.strip("`") for t in tokens[start:end]]


def _lister_hits(word, args, prot) -> bool:
    if word == "pgrep":
        return _pgrep_like(args, prot)
    if word == "pidof":
        return any(_image_hits(a, prot) for a in args if not a.startswith("-"))
    if word in ("get-process", "gps"):
        named = [a for a in args if not a.startswith("-")]
        return any(_image_hits(v, prot) for a in named for v in a.split(","))
    return False


def _runs_payload(previous: str, stage_cmd: str) -> bool:
    flag = previous.lower()
    flag = flag[1:] if flag.startswith("//") else flag
    interpreter = stage_cmd in _INTERPRETERS or stage_cmd.startswith("python")
    return (interpreter and flag in _PAYLOAD_FLAGS) or _word(previous) in _PAYLOAD_WORDS


def _is_wrapper_option(wrapper: str, token: str) -> bool:
    if token.startswith("-") or token == "" or _NUMERIC_RE.fullmatch(token):
        return True
    return wrapper in ("cmd", "start") and token.startswith("/")


def _takes_value(wrapper: str, token: str) -> bool:
    return token.lower() in _WRAPPER_VALUE_OPTIONS.get(wrapper, ())


def _probe_only(word, args) -> bool:
    """kill -0 / -s 0 / -n 0 only tests that the pids exist."""
    return word == "kill" and (
        args[:1] == ["-0"] or (args[:1] in (["-s"], ["-n"]) and args[1:2] == ["0"])
    )


def _excludes_studio(pattern: str, prot: Protected) -> bool:
    """grep -v drops Studio only if it drops every protected process line."""
    lines = prot.cmdlines or tuple(_bare(n) for n in prot.names)
    return all(
        _regex_hits(pattern, Protected(prot.pids, prot.pgid, (), (line,)), True, False, False)
        for line in lines
    )


def _group_kills(has_killer, lister, has_ps, greps, excludes, prot) -> bool:
    # A grep downstream of the listing keeps Studio only if it matches Studio too.
    kept = all(_regex_hits(g, prot, True, False) for g in greps)
    kept = kept and not any(_excludes_studio(x, prot) for x in excludes)
    return has_killer and kept and (lister or (has_ps and bool(greps)))


def _scan(text: str, prot: Protected, depth: int) -> bool:
    for tokens in _tokenizations(text):
        # Per pipeline: in `pgrep python; kill 1234` the listing feeds no kill.
        has_killer = lister = has_ps = False
        greps, excludes = [], []
        # Only a word in command position runs: `echo pkill python` prints, it does not kill.
        stage_start, pending, skip_value, stage_cmd = True, None, False, ""
        for i, token in enumerate(tokens):
            if token in _SEPARATORS:
                if token not in _PIPELINE_TOKENS:
                    if _group_kills(has_killer, lister, has_ps, greps, excludes, prot):
                        return True
                    has_killer = lister = has_ps = False
                    greps, excludes = [], []
                stage_start, pending, skip_value, stage_cmd = True, None, False, ""
                continue
            # Only payloads an interpreter executes (bash -c, cmd /c, powershell -Command, python -c, eval).
            if depth < _MAX_DEPTH and i and _runs_payload(tokens[i - 1], stage_cmd):
                if _scan(token, prot, depth + 1) or python_kills_studio(token, prot):
                    return True
            word = _word(token)
            if stage_start:
                at_command = not _ASSIGNMENT_RE.match(token)
            elif pending:
                at_command = not (skip_value or _is_wrapper_option(pending, token))
                skip_value = not at_command and not skip_value and _takes_value(pending, token)
            else:
                at_command = token.startswith(("`", "$("))
            if not at_command:
                continue
            stage_start, stage_cmd, skip_value = False, word, False
            pending = word if word in _WRAPPERS else None
            args = _args_after(tokens, i + 1)
            if word in _KILLERS:
                has_killer = has_killer or not _probe_only(word, args)
                if _HANDLERS[word](args, prot):
                    return True
            elif _lister_hits(word, args, prot):
                lister = True
            elif word == "ps":
                has_ps = True
            elif word in ("grep", "findstr"):
                patterns = [a for a in args if not a.startswith("-") and not a.startswith("/")]
                inverted = any(a in ("-v", "--invert-match", "/v", "/V") for a in args)
                if patterns:
                    (excludes if inverted else greps).append(patterns[0])
        if _group_kills(has_killer, lister, has_ps, greps, excludes, prot):
            return True
    return False


def kills_studio(command: str, prot: "Protected | None" = None) -> bool:
    if not command or not any(
        k in command.lower() for k in ("kill", "stop-process", "spps", "wmic")
    ):
        return False
    prot = prot or protected()
    texts = {command, command.replace("^", "")}
    return any(_scan(text, prot, 0) for text in texts)


def python_kills_studio(code: str, prot: "Protected | None" = None) -> bool:
    if not code or not any(k in code.lower() for k in ("kill", "stop-process", "spps", "wmic")):
        return False
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return False
    texts = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if not (name in _PY_EXEC_CALLS or name.startswith(("spawn", "exec"))):
            continue
        # Only what runs: os.system(cmd), subprocess.run(args), never input= or env= data.
        if name.startswith(("spawn", "exec")) or name == "create_subprocess_exec":
            commands = list(node.args)
        else:
            commands = node.args[:1]
        commands += [k.value for k in node.keywords if k.arg in ("args", "cmd", "command")]
        # Variadic argv: create_subprocess_exec(prog, *args); execl / spawnl(file, arg0, *args).
        strings = [
            a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str)
        ]
        if name == "create_subprocess_exec" and strings:
            texts.append(shlex.join(strings))
        elif name.startswith(("execl", "spawnl")) and len(strings) > 1:
            texts.append(shlex.join(strings[1:]))
        for arg in commands:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                texts.append(arg.value)
            elif (
                isinstance(arg, (ast.List, ast.Tuple))
                and arg.elts
                and all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in arg.elts)
            ):
                texts.append(shlex.join(e.value for e in arg.elts))
    return any(kills_studio(text, prot) for text in texts)


def refusal(prot: "Protected | None" = None) -> str:
    prot = prot or protected()
    image = os.path.basename(sys.executable)
    pid = os.getpid()
    if sys.platform == "win32":
        how = (
            f'list candidates with `tasklist /FI "IMAGENAME eq {image}"`, then '
            "`taskkill /PID <pid> /F` for the one you mean"
        )
    else:
        how = "find it with `pgrep -af <script name>`, then `kill <pid>`"
    return (
        f"Blocked: this command would also stop Unsloth Studio itself ({image}, PID {pid}), "
        "ending this chat and anything Studio is running. Stop only the process you mean, by its "
        f"PID: {how}. Never target PID {pid}. A script you start can write os.getpid() to a file "
        "so it is easy to stop later."
    )
