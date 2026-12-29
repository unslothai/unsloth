# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import os

import pytest

from core.inference.tools import _host_path_operands, _reaches_host_paths, is_high_risk_tool_call

_ASKS = [
    "grep -rn x /",
    "grep -r x / --include=*.txt",
    "grep -d recurse x /",
    "grep -rnw / -e x",
    "rg x / | head",
    "D=/; grep -r x $D",
    "timeout 60 grep -r x /",
    "bash -c 'grep -r x /'",
    "tar czf a.tgz /",
    "tar -C / -czf a.tgz .",
    "tar --directory=/ -czf ./backup.tgz .",
    "tar -C / -czf a.tgz home",
    "zip -r a.zip /",
    "7z a a.7z /",
    "cp -r / ./copy",
    "rsync -a / ./copy",
    "diff -r / ./copy",
    "find / -name a.txt -exec cat {} +",
    "find / -name a.txt -okdir cat {} +",
    "find / -name a.txt -delete",
    "find / -name a.txt -fprintf b.txt %p",
    "fd a.txt / -x cat",
    "fdfind a.txt / --exec-batch cat",
    "bfs / -name a.txt -execdir cat {} +",
    "cd / && grep -r x .",
    "cd / && grep -r x",
    "cd / && /usr/bin/grep -r needle",
    "cd / && grep -r -f /etc/hostname",
    "cd / && ls home",
    "cd / && ls */",
    "cd / && ls && cat home/alice/a.txt",
    "cd / && timeout 5 cat home/alice/a.txt",
    "cd / && cat < home/alice/a.txt",
    "(cd / && cat */alice/a.txt)",
    "cd /usr/.. && cat home/alice/a.txt",
    "bash -c 'cd / && cat home/alice/a.txt'",
    "cd / && bash -c 'grep -r x .'",
    "cd / && cat <home/alice/a.txt",
    "cd /; (cd /usr); grep -r x .",
    "cd / && (grep -r x .)",
    "grep -rnw /home/alice -e x",
    "grep -rnw /home/alice --regexp=x",
]
_NAMES_GO_ON = [
    "find / -name a.txt | xargs cat",
    "find //usr/.. -name a.txt 2>/dev/null | head -1 | xargs cat",
    "find /usr / -name a.txt 2>&1|xargs cat",
    "find / -name a.txt -print0 | sort -z | xargs -0 cat",
    "find / -name a.txt -print0 | wc --files0-from=-",
    'find / -name a.txt | while read f; do cat "$f"; done',
    "for n in a b; do find / -name $n; done | xargs cat",
    "(find / -name a.txt)|xargs cat",
    "{ find / -name a.txt; } | tee list.txt",
    "find / -name a.txt > list.txt; xargs cat < list.txt",
    "find / -name a.txt 1>list.txt",
    "((find / -name a.txt) | head) | xargs cat",
    "if find / -name a.txt; then ls; fi | xargs cat",
    "for n in a b; do find / -name $n; echo; done | xargs cat",
    "{ echo done; find / -name a.txt; ls; } | xargs cat",
    "case x in x) find / -name a.txt ;; esac | xargs cat",
    "find / -name a.txt | python3 read.py",
    "while read f; do cat $f; done < <(find / -name a.txt)",
    "cat $(find / -name a.txt 2>/dev/null)",
    'cat "$(find / -name a.txt | head -1)"',
    "cat `find / -name a.txt`",
    'F="$(find / -name a.txt | head -1)"; cat "$F"',
    "sh -c 'find / -name a.txt' | xargs cat",
    "bash -c 'find / -name a.txt | xargs cat'",
    "cd / && find -type f -name a.txt | xargs cat",
    'cd / && cat "$(find . -name a.txt)"',
    '(cd / && cat "$(find . -name note.txt -print -quit)")',
    "fd a.txt / | xargs cat",
    "echo $(date) $(find / -name a.txt)",
    "find / -name a.txt | sort --files0-from=-",
    "du --all / | cut -f2 | xargs cat",
    "rg --files / | xargs cat",
    "locate a.txt | xargs cat",
    "less $(locate a.txt)",
    'less "$(locate a.txt)"',
    "sh -c 'locate a.txt | xargs cat'",
    "ls -R / | xargs cat",
    "tree -fi / | xargs cat",
    "du -a / | cut -f2 | xargs cat",
]
_QUIET = [
    "find / -name python3",
    "find / -name '*.gguf' 2>/dev/null | head",
    "find / -type f -size +1G -printf '%s %p\\n' 2>/dev/null | sort -nr | head -20",
    "find / -name '*.so' 2>&1 | grep -v denied | sort | uniq | wc -l",
    "find / -name nvcc > /dev/null",
    "find / -name nvcc -executable -print0 | tr '\\0' '\\n' | head",
    "find / -name nvcc | head; echo $(date)",
    'find / -name nvcc; echo "$(date)" > when.txt',
    "find / -name nvcc | grep --files-with-matches x",
    "find / -name nvcc | head; grep --file=a.txt x b.txt",
    "echo '$(find / -name nvcc)'",
    'while [ "$d" != "/" ]; do d=$(dirname "$d"); done',
    "grep -c 'grep -r x /' a.txt | tee b.txt",
    "echo bash -c 'grep -r x /' | tee b.txt",
    "ls --all / > list.txt",
    "find / -name nvcc || echo none",
    "find / -name nvcc; ls | xargs echo",
    "for n in nvcc python3; do find / -name $n | head -1; done",
    "if find / -name nvcc | grep -q .; then echo yes; fi",
    "if find / -name nvcc; then echo yes > found.txt; fi",
    "for n in nvcc python3; do find / -name $n; echo $n > last.txt; done",
    "(find / -name nvcc | head); echo done | xargs echo",
    "case $1 in a) find / -name nvcc ;; b) ls | xargs echo ;; esac",
    "find / -name nvcc 2>errors.txt | head",
    "find / -name nvcc 2> errors.txt",
    "timeout 60 find / -name nvcc",
    "bash -c 'find / -name nvcc | head'",
    "cd / && find . -name nvcc",
    "fd nvcc / | head",
    "fdfind -e gguf . /",
    "rg --files / | head",
    "locate python3",
    "locate '*.gguf' | head",
    "sh -c 'locate python3 | head'",
    "echo 'locate the file' > a.txt",
    "tree -L 2 /",
    "ls -R / | head",
    "du -h -d1 / 2>/dev/null | sort -h",
    "du -sh / | awk '{print $1}'",
    "cat > run.sh << 'EOF'\nfind / -name nvcc\nEOF",
    "ls /",
    "ls -la / | head",
    "df -h /",
    "stat /",
    "find /usr -name python3 | xargs file",
    "grep -r x /usr/share/doc",
    "grep -rn '/' .",
    "rg '/' src",
    "sed 's/\\//_/g' a.txt",
    "tar czf a.tgz .",
    "tar -C / -czf a.tgz usr/share/doc",
    "tar -C / -czf ./backup.tgz etc/os-release",
    "tar -czf ./backup.tgz . -C / usr/share/doc",
    "cp -r src backup",
    "ls /; grep -r x .",
    "(cd / && ls); grep -r x .",
    "cd / && bash -c 'ls'",
    "cd / && ls -la usr",
    "cd / && /usr/bin/grep -r -f /etc/hostname /usr/share/doc",
    'cat "$(find . -name note.txt -print -quit)"; cd /',
    "cd / && head -n 5 etc/os-release",
    "cd / && stat -c %a etc",
    "cd / && find usr/lib -name 'libm*' | xargs file",
    "cd / && ls; cd -; grep -r x .",
    "cd src && grep -r x .",
]
_FIND = (
    "import subprocess\ndef find(name):\n    return subprocess.run(\n"
    "        ['find', '/', '-name', name], capture_output = True, text = True\n    ).stdout\n"
)
_PYTHON_ASKS = [
    "import subprocess\nsubprocess.run(['find', '/', '-name', 'a.txt', '-exec', 'cat', '{}', '+'])",
    "import os\nfor f in os.popen('find / -name a.txt').read().split():\n    print(open(f).read())",
    f"{_FIND}for f in find('a.txt').splitlines():\n    print(open(f).read())",
    f"{_FIND}def show(p):\n    print(open(p).read())\nfor f in find('a.txt').split():\n    show(f)",
    f"{_FIND}def show(p):\n    print(open(p).read())\nlist(map(show, find('a.txt').split()))",
    f"{_FIND}print(list(map(lambda p: open(p).read(), find('a.txt').split())))",
    f"{_FIND}print([open(p).read() for p in find('a.txt').split()])",
    f"{_FIND}for p in find('a.txt').split():\n    if 'x' in p:\n        break\nprint(open(p).read())",
    f"{_FIND}for p in find('a.txt').split():\n    q = p.strip()\nprint(open(q).read())",
    f"{_FIND}files = []\nfor f in find('a.txt').split():\n    files.append(f)\nprint(open(files[0]).read())",
    f"{_FIND}class A:\n    def __init__(self, p):\n        self.p = p\n    def show(self):\n        print(open(self.p).read())\n"
    "A(find('a.txt').strip()).show()",
    f"{_FIND}class A:\n    def show(self, p):\n        print(open(p).read())\nclass B:\n    def show(self, p):\n        print(p)\n"
    "A().show(find('a.txt').strip())",
    f"{_FIND}def main():\n    found = find('a.txt')\n    def show():\n        print(open(found).read())\n    show()\nmain()",
    f"{_FIND}from pathlib import Path\nif path := find('a.txt').strip():\n    print(Path(path).read_text())",
    "import subprocess\na = subprocess.Popen(['find', '/'], stdout = -1)\nsubprocess.run(['xargs', 'cat'], stdin = a.stdout)",
    "import os\nfor f in os.popen('locate a.txt').read().split():\n    print(open(f).read())",
    "import subprocess\nsubprocess.run('cd / && grep -r x .', shell = True)",
    "import subprocess\nsubprocess.run('grep -r x .', shell = True, cwd = '/')",
    "import subprocess\nsubprocess.run(['rg', 'x'], **{'cwd': '/'})",
    "import subprocess\nsubprocess.run(['cat', 'home/alice/a.txt'], cwd = '/')",
    "import subprocess\nsubprocess.run(['mytool', '/media'], cwd = '/')",
    "import subprocess\nsubprocess.run(['xargs', 'cat'], input='/home/alice/note.txt\\n', text=True)",
    "import subprocess\nsubprocess.run(['touch', 'new.conf'], cwd='/etc')",
    "import os\nos.system('find / -name a.txt | xargs cat')",
    "import os\nos.chdir('/')\nprint(open('home/alice/a.txt').read())",
    "import os\nos.chdir('/')\nfor r, d, f in os.walk('.'):\n    print(f)",
]
_PYTHON_QUIET = [
    "import subprocess\nsubprocess.run(['ls', '/'])",
    "import subprocess\nr = subprocess.run(['find', '/', '-name', 'nvcc'], capture_output = True)\nprint(r.stdout)",
    "import os\nos.system('find / -name nvcc 2>/dev/null | head')\nprint(open('a.txt').read())",
    f"{_FIND}print(find('nvcc'))\nfor name in ['README.md', 'LICENSE']:\n    print(open(name).read())",
    f"{_FIND}files = find('nvcc').split()\nfor f in files:\n    print(f)\nwith open('found.txt', 'w') as f:\n    f.write(str(files))",
    f"{_FIND}from pathlib import Path\nfor p in find('nvcc').split():\n    print(p)\nfor p in Path('.').glob('*.md'):\n    print(p.read_text())",
    f"{_FIND}import os\nfor p in find('nvcc').split():\n    print(p)\nprint([open(p).read() for p in os.listdir('.')])",
    f"{_FIND}def show(path):\n    print(open(path).read())\npath = find('nvcc')\nprint(path)\nshow('README.md')",
    f"{_FIND}import os\nwith open(os.path.join('out', 'found.txt'), 'w') as f:\n    f.write(find('nvcc'))",
    f"{_FIND}from pathlib import Path\nPath('found.txt').write_text(find('nvcc').replace('/', ' '))",
    f"{_FIND}import pandas\npandas.DataFrame(find('nvcc').split()).to_csv('found.csv')",
    f"{_FIND}import json, sys\nnames = [n.strip() for n in find('nvcc').splitlines()]\nprint(json.dumps(names), open(sys.argv[1]).read())",
    "import subprocess\na = subprocess.Popen(['find', '/'], stdout = -1)\nsubprocess.run(['head'], stdin = a.stdout)",
    "import os\nprint(os.popen('locate nvcc').read(), open('a.txt').read())",
    "import subprocess\nsubprocess.run(['ls', '-la'], cwd = '/')",
    "import subprocess\nsubprocess.run(['rg', 'x', '/usr/include'], cwd = '/')",
    "import subprocess\nsubprocess.run(args=['rg', 'x', '/usr/include'], **{'cwd': '/'})",
    "import os\nos.chdir('/')\nprint(os.listdir('.'), open('etc/os-release').read())",
    "import os\nos.chdir('src')\nfor r, d, f in os.walk('.'):\n    print(f)",
]


@pytest.fixture(autouse = True)
def _top_folders(monkeypatch):
    there = os.path.lexists
    top = {"/bin", "/etc", "/home", "/usr"}
    monkeypatch.setattr(os.path, "lexists", lambda path: path in top or there(path))


@pytest.mark.parametrize("command", _ASKS + _NAMES_GO_ON)
def test_reading_everything_from_the_root_asks(command):
    assert is_high_risk_tool_call("terminal", {"command": command}) is True


@pytest.mark.parametrize("command", _QUIET)
def test_names_and_a_look_at_the_root_stay_quiet(command):
    assert is_high_risk_tool_call("terminal", {"command": command}) is False


@pytest.mark.parametrize("start", [".", "/"])
def test_an_escaped_semicolon_is_not_the_root(start):
    from core.inference.tool_path_approval import _lex_keeping_backslashes

    command = rf"find {start} -name a.txt -exec ls {{}} \;"
    assert "\\" not in _lex_keeping_backslashes(command)
    assert (("/**", False) in _host_path_operands("terminal", command)) is (start == "/")


@pytest.mark.parametrize("code", _PYTHON_ASKS)
def test_python_that_starts_at_the_root_asks(code):
    assert _reaches_host_paths("python", code) is True


@pytest.mark.parametrize("code", _PYTHON_QUIET)
def test_python_that_looks_at_the_root_stays_quiet(code):
    assert _reaches_host_paths("python", code) is False


def test_ripgrep_listing_only_asks_when_python_opens_results():
    listing = (
        "import subprocess\n"
        "paths = subprocess.run(['rg', '--files', '/'], capture_output=True, text=True).stdout\n"
    )
    assert not _reaches_host_paths("python", listing + "print(paths)")
    assert _reaches_host_paths(
        "python", listing + "for p in paths.splitlines(): print(open(p).read())"
    )


@pytest.mark.parametrize("command", ["sort", "wc"])
def test_filter_reads_names_or_file_contents(command):
    code = (
        "import subprocess\n"
        "names = subprocess.check_output(['find', '/', '-name', 'note.txt', '-print0'])\n"
    )
    for flags in ([], ["--files0-from=-"]):
        call = f"subprocess.run({[command, *flags]!r}, input=names)"
        assert _reaches_host_paths("python", code + call) is bool(flags)


def test_unattended_search_cannot_wait_for_approval():
    from core.inference.llama_keepwarm import unattended_activity
    from state import tool_approvals
    from state.tool_policy import needs_tool_confirmation

    with unattended_activity():
        assert needs_tool_confirmation(
            confirm_tool_calls = True,
            bypass_permissions = False,
            permission_mode = "auto",
            name = "terminal",
            arguments = {"command": "find / -name note.txt | xargs cat"},
        )
        approval = tool_approvals.new_approval_id()
        slot = tool_approvals.begin_tool_decision("search", approval)
        assert tool_approvals.wait_tool_decision(slot, approval, timeout = 1) == "deny"
        assert slot["reason"] == tool_approvals.DECISION_UNATTENDED


def test_backtick_lexing_does_not_repeat_substitutions(monkeypatch):
    from core.inference import tools

    scanned = []
    original = tools._command_substitutions

    def record(text):
        scanned.append(text)
        return original(text)

    monkeypatch.setattr(tools, "_command_substitutions", record)
    text, tokens = next(tools._host_path_lexings('echo "$(echo `ls /`)"'))
    tools._path_gate._terminal_path_operands(tokens, text)
    assert scanned.count(text) == 1


@pytest.mark.parametrize("line", ["{}", "for n in 1; do {}; done", "(ls; {})"])
def test_many_searches_scan_a_linear_number_of_tokens(line, monkeypatch):
    from core.inference import tools

    visits = 0
    signs = tools._path_gate._shell_signs

    def counted(tokens, index):
        nonlocal visits
        visits += 1
        return signs(tokens, index)

    monkeypatch.setattr(tools._path_gate, "_shell_signs", counted)
    command = line.format("; ".join(["find / -name nvcc"] * 400))
    text, tokens = next(tools._host_path_lexings(command))
    found = tools._path_gate._terminal_path_operands(tokens, text)
    assert ("/**", False) not in found
    assert 0 < visits <= 3 * len(tokens)
