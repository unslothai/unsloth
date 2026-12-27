# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A comment, a heredoc or a line continuation hides no command from the checks before a terminal call."""

import os
import random
import shlex
import shutil
import subprocess
import sys
import time

import pytest

from core.inference import self_kill_guard, tools

RISKY = "git reset --hard"
HIDDEN = [
    "# note\n{}",
    "# don't\n{}",
    "ls # note\n{}",
    "ls && # note\n{}",
    "ls | # note\n{}",
    "# note\r\n{}",
    "echo a#b; {}",
    "echo a\\ #b; {}",
    "echo $#; {}",
    "echo ${{x#y}}; {}",
    "echo ${{x/ #/}}; {}",
    "echo $'a\\'#'; {}",
    "echo `ls # note`; {}",
    'echo "$(ls "a #b")"; {}',
    'echo "$(# note\n{})"',
    'echo "$({})"',
    "(# note\n{})",
    "if true; then # note\n{}\nfi",
    "bash -c '# note\n{}'",
    "eval '# note\n{}'",
    "cat <<EOF\n# a\nEOF\n{}",
    "cat <<EOF\nit's\nEOF\n{}",
    'cat <<EOF\n"\nEOF\n{}; echo "x"',
    "cat <<E # note\nx\nE\n{}",
    "cat <<EOF\nE\\\nOF\n{}\nEOF",
    "cat <<EOF\n$(# note\n{})\nEOF",
    "bash <<'EOF'\n# note\n{}\nEOF",
    "echo $((1<<2)) # note\n{}\n2",
    "echo $(\\\n(1<<2))\n#\n{}",
    "echo ${{x#y}} #\\\n {}",
    "cat <<E\\\nOF\nit's\nEOF\n{}",
    'echo "$(case a in\n# )\n a) ls\n{};; esac)"',
    "bash -c $'# it\\'s\n{}'",
    "bash -c '\necho $'\"'\"'a\\'\"'\"'#'\"'\"' # x\n{}'",
    "ls\v#a; {}",
    "ls <(ls)#a; {}",
    "ls <(# it's )\n{})",
    "[[ $x == #* ]] && {}",
    "[[ $x =~ ^(a|#)$ ]] && {}",
    "echo $[1<<2]\n# '\n{}\n2]",
    "echo $((((1+(2*3))<<2)))\n# '\n{}\n2",
    'echo "$((ls)\n{}\n)"',
    'echo "${{x:-$({})}}"',
    "cat <<E\r\nit's\r\nE\r\n{} # it's",
    "cat <<E $(cat <<F\nit's F\nF\n)\nit's\nE\n# x\n{}",
    "cat <<$'E'\nit's\nE\n# x\n{}",
    "cat <<E\n$(ls # )\n) $(ls # '\n) $({})\nE",
    "# it's\n(\nbash\n) <<'E'\n{}\nE",
    "# it's\n. /dev/stdin <<'E'\n{}\nE",
]


def _asks(command):
    return tools.is_high_risk_tool_call("terminal", {"command": command})


@pytest.mark.parametrize("line", HIDDEN)
def test_a_command_behind_it_asks(line):
    assert _asks(line.format(RISKY))


@pytest.mark.parametrize(
    "split", ["gi\\\nt reset --hard", "git \\\n reset --hard", "git reset --ha\\\nrd"]
)
def test_a_continued_line_is_read_as_one(split):
    assert _asks(split)


@pytest.mark.parametrize(
    "command",
    [
        *(line.format("git status") for line in HIDDEN[:20] if "don't" not in line),
        "bash <<'EOF'\n# it's\necho \"$(git status)\"\nEOF",
        "cat > run.sh <<'EOF'\n# note\neval \"$1\"\nEOF",
        "bash a.sh | tail -1; cat > a.txt <<'EOF'\nit is $5 (a\nEOF",
        'case "$1" in\n  # note\n  a*|*.py) ls ;;\n  *) echo "no" ;;\nesac',
        f"# {RISKY}\nls",
        f"ls # {RISKY}",
        f'echo "# {RISKY}"',
        f"cat > a.py <<'EOF'\n# it's {RISKY}\nprint(1)\nEOF",
        f"cat > notes.txt <<'EOF'\nfirst\n# then\n{RISKY}\nEOF\nls",
    ],
)
def test_what_bash_does_not_run_does_not_ask(command):
    assert not _asks(command)


@pytest.mark.parametrize("line", ["ls {} x", "# note\nls {} x", "cat <<E\nit's\nE\nls {} x"])
def test_the_scan_for_blocked_commands_reads_the_same(line, monkeypatch):
    monkeypatch.setattr(tools, "_shell_is_posix", lambda: True)
    assert "reboot" in tools._find_blocked_commands(line.format("# it's\nenv X=1 reboot; ls"))
    assert not tools._find_blocked_commands(line.format("# reboot"))


@pytest.mark.parametrize("unit", ["$(", "`ls` ", "((", "<<E ", "\"$(ls '", "bash -c '# x\n' "])
def test_deep_or_endless_text_ends_the_scan_without_an_error(unit):
    tools._find_blocked_commands(unit * 1500, posix = True)
    _asks(unit * (4000 // len(unit)))


@pytest.mark.parametrize("unit", ["cat <<E\n$(#\n", "sh <<E\n$(", "sh <<E\n${x:-$(", "bash <<< "])
def test_nested_text_does_not_double_the_work_at_each_level(unit):
    text = unit * (4000 // len(unit))
    start = time.process_time()
    tools._find_blocked_commands(text, posix = True)
    _asks(text)
    assert time.process_time() - start < 3


def test_a_shell_is_blocked_by_the_text_it_reads():
    assert "reboot" in tools._find_blocked_commands("bash <<< '# x\nreboot now'", posix = True)


@pytest.mark.parametrize("line", ["{}", "ls # it's\n{}", "echo a#b; {}", "cat <<E\nx # y\nE\n{}"])
def test_paths_of_the_host_are_seen_behind_it(line):
    command = line.format("cat /home/someone/notes.txt")
    assert tools._reaches_host_paths("terminal", command)
    assert tools._host_path_operands("terminal", command) == [("/home/someone/notes.txt", False)]


def test_the_guard_of_studio_itself_reads_a_continued_line(monkeypatch):
    seen = []
    monkeypatch.setattr(self_kill_guard, "kills_studio", lambda command: seen.append(command))
    monkeypatch.setattr(tools, "_find_blocked_commands", lambda *_a, **_k: {"stop here"})
    tools._bash_exec("ki\\\nll 1 # note")
    assert "kill 1 " in seen


SAFE = (
    "ls|echo hi|grep -n '#' a.txt|echo a#b|echo ${x#y}|echo ${#x}|echo $#|echo a\\ #b|echo 'a # b'|"
    "echo \"it's # x\"|echo $'a\\'#'|echo $'x\\n# y'|git log -1 #x|echo $((1<<2))|echo ${x/ #/}|"
    'echo "$(ls "a #b")"|echo `ls "#"`|ls a"#"b|echo {a,#b}|echo "a \\" # b"'
).split("|")
RISKS = [
    RISKY,
    "git clean -fd",
    "git checkout .",
    "find . -delete",
    "reboot now",
    "find d -exec rm {} +",
]
COMMENTS = [
    "# c",
    "#",
    "# don't",
    '# say "x',
    "# `ls",
    "# $(ls",
    "#; ls",
    "# )",
    "# <<EOF",
    "# a \\",
]


def _random_lines(rng, depth = 0):
    def gap(default = ""):
        return rng.choice(
            [default, "\n", f" {rng.choice(COMMENTS)}\n", f"\n{rng.choice(COMMENTS)}\n"]
        )

    def heredoc():
        word = rng.choice(["EOF", "E"])
        dash, written = rng.choice([("", "%s"), ("", "'%s'"), ("", "\\%s"), ("-", '"%s"')])
        text = [*COMMENTS, "it's", 'say "x', "x = 1  # y", "a \\", f"$({RISKY})", RISKY, f"{word} "]
        body = "".join(f"{line}\n" for line in rng.choices(text, k = rng.randint(0, 4)))
        owner = rng.choice(["cat", "cat", "bash", "cat > f.sh"])
        after = rng.choice(["", " | cat", f" {rng.choice(COMMENTS)}"])
        return f"{owner} <<{dash}{written % word}{after}\n{body}{word}\n{one(depth + 1)}"

    def one(depth):
        kind = rng.random()
        if kind < 0.3:
            return rng.choice(RISKS)
        if kind < 0.65 or depth > 2:
            return rng.choice(SAFE)
        if kind < 0.75:
            return heredoc()
        inner = gap() + _random_lines(rng, depth + 1)
        if kind < 0.82:
            return rng.choice(["bash -c ", "eval "]) + shlex.quote(inner)
        shape = rng.choice(
            ["({}\n)", "{{ {}\n}}", "if ls; then {}\nfi", "echo $({}\n)", 'echo "$({}\n)"']
        )
        return shape.format(inner)

    joins = ["; ", "\n", " && ", " | ", " || ", "\r\n", None, None]
    out = one(depth)
    for _ in range(rng.randint(0, 2)):
        out += (rng.choice(joins) or gap("\n")) + one(depth)
    return out


@pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("bash"), reason = "runs the lines in bash"
)
def test_what_bash_runs_of_random_lines_is_what_asks(tmp_path):
    """The programs are stand-ins that note their arguments: none of them does anything."""
    programs, work, seen = tmp_path / "bin", tmp_path / "work", tmp_path / "seen"
    programs.mkdir()
    work.mkdir()
    bash = shutil.which("bash")
    for name in ("git", "find", "reboot", "ls", "grep", "rm"):
        stand_in = programs / name
        stand_in.write_text(
            f"#!{bash}\nprintf '%s\\1' {name} \"$@\" >> {shlex.quote(str(seen))}\n"
            f"printf '\\2' >> {shlex.quote(str(seen))}\n"
        )
        stand_in.chmod(0o755)
    for name in ("cat", "bash"):
        os.symlink(shutil.which(name), programs / name)
    rng = random.Random(int(os.environ.get("BASH_LINES_SEED", "1")))
    risky_runs = 0
    for _ in range(int(os.environ.get("BASH_LINES_RUNS", "400"))):
        command = _random_lines(rng)
        while rng.random() < 0.25 and len(command) > 2:
            at = rng.randrange(1, len(command))
            command = f"{command[:at]}\\\n{command[at:]}"
        seen.write_bytes(b"")
        subprocess.run(
            [bash, "-c", command],
            cwd = work,
            env = {"PATH": str(programs)},
            stdin = subprocess.DEVNULL,
            stdout = subprocess.DEVNULL,
            stderr = subprocess.DEVNULL,
            timeout = 30,
        )
        calls = seen.read_bytes().decode(errors = "replace").split("\2")[:-1]
        ran = [shlex.join(call.split("\1")[:-1]) for call in calls]
        if risky := [call for call in ran if _asks(call)]:
            risky_runs += 1
            assert _asks(command), (command, risky)
    assert risky_runs > 100


@pytest.mark.parametrize(
    "name",
    [
        *("${f#*:}", "${f##*:}", "${f%%*:}", "${f/*:/}", "${f//[^0-9]/}"),
        *("${f:-${g#*:}}", "${f#${g}*}", "${f[0]}", "${f[$i]}"),
    ],
)
def test_a_pattern_inside_an_expansion_is_no_file_pattern(name):
    command = f"for f in a:1,2 b:3,4; do sed -n {name}p a.txt; done"
    assert _asks(command)
    assert not tools._find_blocked_commands(command, posix = True)
    assert tools._find_blocked_commands(f"sed -n {name}p* a.txt", posix = True) == {"sed"}


@pytest.mark.parametrize(
    "command",
    [
        *("sed ${a:-*}", "sed ${a+*} f", "sed ${a/x/*} f", "sed ${a#x}* f", "sed ${!-*}"),
        *("sed '${p' a; sed *", "echo '${'; sed *", "echo \\${; sed *", "echo ${; sed *"),
        *("echo $${; sed * }", "echo ${a#{}; sed *", "echo ${a#'{'}; sed *", "cat ${a#<(sed *)}"),
        *("sed ${a#*'}'} f", "sed ${a:-'q'${b[*]}} f", "sed '${'${b[*]} f", "echo a#b '${'; sed *"),
    ],
)
def test_a_file_pattern_beside_an_expansion_still_counts(command):
    assert tools._find_blocked_commands(command, posix = True) == {"sed"}


def test_the_mark_for_a_hash_is_not_taken_for_one_of_the_users():
    for body in ("'echo \x05 ; rm y'", "$'echo \\005 ; rm y'"):
        command = f"echo a#b; bash -c {body}"
        assert _asks(command)
        assert "rm" in tools._find_blocked_commands(command, posix = True)
    assert _asks("echo a#b; sed 's\x05a\x05r#x\x05e' f")
    assert tools._find_blocked_commands("echo x#y; s[e#]d *", posix = True) == {"s[e#]d"}


def test_a_hash_that_is_text_leaves_the_later_words_readable():
    line = "for r in 1,2; do sed -n ${r}p a.txt; done"
    assert _asks(line)
    assert _asks(f"x=${{y#z}}; {line}")
    assert not _asks("x=${y#z}; sed -n 3p a.txt")
