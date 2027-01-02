# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import sys

import pytest

from core.inference import os_sandbox, tool_path_approval, tools
from core.inference.os_sandbox import PreparedSandboxLaunch, ToolExecutionRecord, ToolLaunchPlan

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason = "POSIX paths")

_SESSION = "__LOCALID_approved_paths"


@pytest.fixture(autouse = True)
def _grants_under_tmp(tmp_grants_allowed):
    pass


@pytest.fixture
def host(tmp_path, monkeypatch):
    home = tmp_path / "home" / "alice"
    (home / ".ssh").mkdir(parents = True)
    (home / ".ssh" / "id_rsa").write_text("key\n")
    (home / ".ssh" / "authorized_keys").write_text("key\n")
    (home / ".bashrc").write_text("# rc\n")
    data = tmp_path / "srv" / "data"
    data.mkdir(parents = True)
    (data / "sales.csv").write_text("a,b\n")
    workspace = tmp_path / "workspace"
    (workspace / ".cache").mkdir(parents = True)
    monkeypatch.setenv("HOME", str(home))
    # Only system roots are silent, so the temp folders read as host paths.
    monkeypatch.setattr(
        tool_path_approval, "_silent_roots", lambda: (("/usr", "/bin", "/lib", "/etc"), ())
    )
    return {
        "home": os.path.realpath(home),
        "data": os.path.realpath(data),
        "workspace": os.path.realpath(workspace),
        "workdir": tmp_path / "chat",
    }


def _jailed(monkeypatch, workdir):
    planned: list = []

    def prepare(plan):
        planned.append(plan)
        return PreparedSandboxLaunch(
            argv = ("true",),
            workdir = plan.workdir,
            env = plan.env,
            preexec_fn = plan.preexec_fn,
            backend = "bubblewrap",
            execution_record = ToolExecutionRecord(
                requested_mode = plan.requested_mode,
                effective_mode = "os_isolated",
                environment = sys.platform,
                backend = "bubblewrap",
                profile_id = "test",
                probe_generation = "test",
                os_isolation = True,
                retained_safeguards = (),
            ),
        )

    workdir.mkdir(exist_ok = True)
    monkeypatch.setattr(os_sandbox, "prepare_tool_launch", prepare)
    monkeypatch.setattr(tools, "_get_workdir", lambda session_id = None: str(workdir))
    monkeypatch.setattr(tools, "_account_confinement", lambda: None)
    return planned


def _grants(plans):
    return [(p.requested_mode, p.approved_read_paths, p.approved_write_paths) for p in plans]


def test_an_approved_read_of_a_named_file_grants_exactly_that_file(host, monkeypatch):
    planned = _jailed(monkeypatch, host["workdir"])
    sales = os.path.join(host["data"], "sales.csv")
    code = f"print(open({sales!r}).read())"
    assert tools._reaches_host_paths("python", code)
    tools._python_exec(code, None, 60, _SESSION, host_access_approved = True)
    assert _grants(planned) == [("auto", (sales,), ())]
    record = tools._last_tool_execution_record
    assert record.os_isolation and f"approved_read:{sales}" in record.limitations


def test_an_approved_document_grants_exactly_that_file(host, monkeypatch):
    planned = _jailed(monkeypatch, host["workdir"])
    report = os.path.join(host["data"], "report.pdf")
    with open(report, "wb") as f:
        f.write(b"%PDF-1.4")
    code = f"import fitz\nprint(fitz.open({report!r})[0].get_text())"
    assert tools._reaches_host_paths("python", code)
    tools._python_exec(code, None, 60, _SESSION, host_access_approved = True)
    assert _grants(planned) == [("auto", (report,), ())]


def test_an_approved_write_to_a_new_file_grants_its_folder(host, monkeypatch):
    planned = _jailed(monkeypatch, host["workdir"])
    target = os.path.join(host["data"], "out.csv")
    tools._bash_exec(f"echo x > {target}", None, 60, _SESSION, host_access_approved = True)
    assert _grants(planned) == [("auto", (), (host["data"],))]


def test_an_approved_rm_of_a_host_file_grants_a_removable_target(host, monkeypatch):
    planned = _jailed(monkeypatch, host["workdir"])
    target = os.path.join(host["data"], "sales.csv")
    tools._bash_exec(f"rm {target}", None, 60, _SESSION, host_access_approved = True)
    # Linux binds a file grant onto itself, which rm cannot unlink: the vetted folder is granted instead.
    expected = host["data"] if sys.platform.startswith("linux") else target
    assert _grants(planned) == [("auto", (), (expected,))]


def test_an_approved_path_grants_exactly_that_file_through_a_function(host, monkeypatch):
    planned = _jailed(monkeypatch, host["workdir"])
    sales = os.path.join(host["data"], "sales.csv")
    code = f"def show(name):\n    print(open(name).read())\nshow({sales!r})"
    assert tools._reaches_host_paths("python", code)
    tools._python_exec(code, None, 60, _SESSION, host_access_approved = True)
    assert _grants(planned) == [("auto", (sales,), ())]


def test_an_approved_write_in_a_function_grants_its_folder(host, monkeypatch):
    planned = _jailed(monkeypatch, host["workdir"])
    code = (
        "import os\ndef by_year(folder):\n    for name in os.listdir(folder):\n"
        "        os.makedirs(os.path.join(folder, '2020'), exist_ok = True)\n"
        f"by_year({host['data']!r})"
    )
    tools._python_exec(code, None, 60, _SESSION, host_access_approved = True)
    assert _grants(planned) == [("auto", (), (host["data"],))]


@pytest.mark.parametrize("exists", [True, False])
def test_the_reported_cache_dir_call_stays_jailed_without_the_home(host, monkeypatch, exists):
    planned = _jailed(monkeypatch, host["workdir"])
    cache = os.path.join(host["workspace"], ".cache")
    if not exists:
        os.rmdir(cache)
    command = f"./preflight.sh --cache-dir {cache}"
    assert tools._reaches_host_paths("terminal", command)
    tools._bash_exec(command, None, 60, _SESSION, host_access_approved = True)
    assert _grants(planned) == [("auto", (cache,) if exists else (), ())]
    for plan in planned:
        for path in (*plan.approved_read_paths, *plan.approved_write_paths):
            assert not os_sandbox._is_within(host["home"], path)


@pytest.mark.parametrize(
    "operand, writing",
    [
        ("{home}", False),
        ("{home}/.ssh", False),
        ("{home}/new.txt", True),
        ("{home}/.ssh/authorized_keys", True),
        ("{home}/.bashrc", True),
        ("{parent}", False),
        ("/", False),
    ],
)
def test_the_home_its_parents_and_credential_writes_are_never_granted(host, operand, writing):
    path = operand.format(home = host["home"], parent = os.path.dirname(host["home"]))
    assert tools._vetted_host_grant(path, writing) is None


def test_a_named_credential_file_is_readable_but_never_through_a_link(host, tmp_path):
    key = os.path.join(host["home"], ".ssh", "id_rsa")
    assert tools._vetted_host_grant(key, False) == key
    link = os.path.join(host["data"], "notes.txt")
    os.symlink(key, link)
    assert tools._vetted_host_grant(link, False) is None


def test_a_writable_folder_never_holds_a_config_folder(host):
    rc_folder = os.path.join(host["data"], "proj")
    os.makedirs(rc_folder)
    os.makedirs(os.path.join(rc_folder, ".config"))
    assert tools._vetted_host_grant(rc_folder, True) is None
    assert tools._vetted_host_grant(rc_folder, False) == rc_folder


def test_an_unapproved_call_is_unchanged(host, monkeypatch):
    planned = _jailed(monkeypatch, host["workdir"])
    sales = os.path.join(host["data"], "sales.csv")
    tools._bash_exec(f"cat {sales}", None, 60, _SESSION)
    assert _grants(planned) == [("auto", (), ())]
    assert not any(
        item.startswith("approved_") for item in tools._last_tool_execution_record.limitations
    )


def test_an_api_key_approval_grants_nothing(host, monkeypatch):
    planned = _jailed(monkeypatch, host["workdir"])
    monkeypatch.setattr(tools, "_api_host_access_refused", lambda: True)
    plan = ToolLaunchPlan(
        argv = ("true",), workdir = str(host["workdir"]), env = {}, requested_mode = "auto"
    )
    sales = os.path.join(host["data"], "sales.csv")
    tools._prepare_tool_launch(
        plan, host_access_approved = True, host_paths = ("terminal", f"cat {sales}")
    )
    assert _grants(planned) == [("required", (), ())]


def test_the_card_names_the_grants_only_when_the_os_sandbox_works(host, monkeypatch):
    from state.tool_approvals import sandbox_paths_for_card

    sales = os.path.join(host["data"], "sales.csv")
    arguments = {"command": f"cat {sales}"}
    monkeypatch.setattr(os_sandbox, "cached_tool_capability", lambda tool: (True, "bubblewrap", ""))
    assert sandbox_paths_for_card("terminal", arguments, _SESSION, "high").card() == {
        "read": [sales],
        "write": [],
    }
    assert sandbox_paths_for_card("terminal", arguments, _SESSION, "low") is None
    assert sandbox_paths_for_card("terminal", {"command": "ls"}, _SESSION, "high") is None
    monkeypatch.setattr(os_sandbox, "cached_tool_capability", lambda tool: None)
    assert sandbox_paths_for_card("terminal", arguments, _SESSION, "high") is None


def test_the_windows_card_names_the_folder_mxc_grants_for_a_file(host, monkeypatch):
    from state.tool_approvals import sandbox_paths_for_card

    sales = os.path.join(host["data"], "sales.csv")
    monkeypatch.setattr(os_sandbox, "cached_tool_capability", lambda tool: (True, "mxc", ""))
    monkeypatch.setattr(tools.sys, "platform", "win32")
    approval = sandbox_paths_for_card("terminal", {"command": f"cat {sales}"}, _SESSION, "high")
    assert approval.card() == {"read": [host["data"]], "write": []}
    assert approval.grants() == ((sales,), (), ())


def test_backends_never_receive_a_root_home_or_ancestor_grant(tmp_path, monkeypatch):
    # tools.py vets every grant; os_sandbox drops the broad ones again before any backend sees them.
    from core.inference import os_sandbox

    home = tmp_path / "home" / "u"
    (home / "Documents").mkdir(parents = True)
    monkeypatch.setenv("HOME", str(home))
    named = str(home / "Documents")
    kept = os_sandbox._never_broad_grants((os.sep, str(home), str(home.parent), named, "relative"))
    assert kept == (named,)


_TEXT = "see /news/today\nit's in ~/x > /srv/y; rm /srv/z"


@pytest.mark.parametrize(
    "command",
    [
        f"cat > notes.txt <<'EOF'\n{_TEXT}\nEOF",
        f"cat <<EOF > notes.txt\n{_TEXT}\nEOF\n",
        f"cat <<'EOF' | tee notes.txt\n{_TEXT}\nEOF",
        f'# Notes\nmkdir -p out && cat > out/a.txt <<-"END"\n\t{_TEXT}\n\tEND\nls out',
        f"cat > a.txt <<'A'\n{_TEXT}\nA\ncat > b.txt <<'B'\n{_TEXT}\nB",
    ],
)
def test_heredoc_text_that_is_only_copied_names_no_host_path(host, command):
    assert not tools._reaches_host_paths("terminal", command)
    outside = command.replace("cat", f"cat {host['data']}/sales.csv", 1)
    assert tools._host_path_operands("terminal", outside) == [(f"{host['data']}/sales.csv", False)]


@pytest.mark.parametrize(
    "command",
    [
        "bash <<'EOF'\n{}\nEOF",
        "python3 - <<'EOF'\nopen('/srv/x').read()\nEOF",
        "sh -c \"$(cat <<'EOF'\n{}\nEOF\n)\"",
        "cat <<'EOF' | bash\n{}\nEOF",
        "cat <<'EOF' | tee run.sh | sh\n{}\nEOF",
        "cat <<'EOF' | xargs cat\n/srv/x\nEOF",
        "tee >(bash) <<'EOF'\n{}\nEOF",
        "cat > run.sh <<'EOF'\n{}\nEOF\nbash run.sh",
        "cat > run.sh <<'EOF' && . ./run.sh\n{}\nEOF",
        "cat() {{ bash; }}\ncat <<'EOF'\n{}\nEOF",
        "PATH=. cat <<'EOF'\n{}\nEOF",
        "cat > notes.txt <<EOF\n$({})\nEOF",
        "cat > notes.txt <<EOF\n`{}`\nEOF",
        "cat > notes.txt <<EOF\n$HOME {}\nEOF",
        "cat > notes.txt <<'EOF'\n{}\n",
        "cat > notes.txt <<'EOF'\nx\nEOF\n{}",
        "cat > notes.txt <<'A' <<'B'\nx\nA\ny\nB\n{}",
        "cat > notes.txt <<'EOF' &\n{}\nEOF",
        "tee /srv/x <<< hi",
    ],
)
def test_heredoc_text_that_may_run_still_names_host_paths(host, command):
    assert tools._reaches_host_paths("terminal", command.format("cat /srv/x"))


@pytest.mark.parametrize(
    "code, outside",
    [
        ("p = Path('out/a.txt')\np.parent.mkdir()\np.write_text('/srv/x')", False),
        ("d = Path('out/a.txt').parent\n(d / 'b.txt').write_text('/srv/x')", False),
        ("Path('/srv/x/a.txt').parent.mkdir()", True),
        ("d = Path('/srv/x/a.txt').parent\n(d / 'b.txt').unlink()", True),
        ("(Path('a').parent / '../x').write_text('/')", True),
        ("Path('a/b').parents[3].mkdir()  # /", True),
        ("Path(name).parent.mkdir()  # /", True),
        ("Path('a').absolute().parent.parent.mkdir()  # /", True),
        ("Path('link').resolve().parent.mkdir()  # /", True),
        ("from os.path import realpath as r\nPath(r('link')).parent.mkdir()  # /", True),
        ("p = Path('a/b')\np = p2 = make()\np.parent.mkdir()  # /", True),
        ("p = Path('a/b')\ndef f(p): p.parent.mkdir()\nf(make())  # /", True),
        ("for p in [Path('a/b'), Path('/srv/x/y')]: p.parent.mkdir()", True),
        ("p, q = Path('/srv/x/y'), 1\np.parent.mkdir()", True),
    ],
)
def test_the_parent_of_a_literal_path_is_its_folder(host, code, outside):
    code = f"from pathlib import Path\n{code}"
    assert tools._reaches_host_paths("python", code) is outside
    # Whether the call asks at all is another check, and stays as strict as it was.
    assert tools._path_gate._python_reaches_outside_sandbox(tools._parse_python(code)[0], code)


def _card(monkeypatch, kind, text):
    monkeypatch.setattr(os_sandbox, "cached_tool_capability", lambda tool: (True, "bubblewrap", ""))
    return tools.approval_sandbox_paths(kind, {"code" if kind == "python" else "command": text})


@pytest.mark.parametrize(
    "command",
    [
        "cat {data}/sales.csv",
        "  cat {data}/sales.csv\n",
        "rm {data}/sales.csv",
        "echo x > {data}/out.csv",
        "cat {data}/*.csv",
        "cat {data}/missing.csv",
        "sort {data}/sales.csv -o {data}/sales.csv",
    ],
)
def test_a_scoped_approval_runs_with_the_grants_a_plain_one_gets(host, monkeypatch, command):
    planned = _jailed(monkeypatch, host["workdir"])
    command = command.format(**host)
    approval = _card(monkeypatch, "terminal", command)
    tools._bash_exec(command, None, 60, _SESSION, host_access_approved = True)
    tools._bash_exec(command, None, 60, _SESSION, host_access_approved = approval)
    plain, scoped = _grants(planned)
    assert plain == scoped


def test_a_skill_script_keeps_its_approved_argument(host, monkeypatch):
    planned = _jailed(monkeypatch, host["workdir"])
    skill = os.path.join(host["workspace"], "skill")
    os.mkdir(skill)
    script = os.path.join(skill, "run.sh")
    with open(script, "w") as stream:
        stream.write("cat $1\n")
    monkeypatch.setattr(os_sandbox, "trusted_tool_folder_roots", lambda: (skill,))
    command = f"{script} {host['data']}/sales.csv"
    assert tools._with_script_runner(command) == f"bash {command}"
    approval = _card(monkeypatch, "terminal", command)
    tools._bash_exec(command, None, 60, _SESSION, host_access_approved = approval)
    assert os.path.join(host["data"], "sales.csv") in planned[0].approved_read_paths


def test_a_file_saved_again_after_the_card_is_still_granted(host, monkeypatch):
    planned = _jailed(monkeypatch, host["workdir"])
    sales = os.path.join(host["data"], "sales.csv")
    approval = _card(monkeypatch, "terminal", f"cat {sales}")
    with open(sales + ".tmp", "w") as stream:
        stream.write("a,b,c\n")
    os.replace(sales + ".tmp", sales)
    tools._bash_exec(f"cat {sales}", None, 60, _SESSION, host_access_approved = approval)
    assert _grants(planned) == [("auto", (sales,), ())]


@pytest.mark.parametrize("swap", ["file", "folder", "link"])
def test_a_path_redirected_after_the_card_is_not_granted(host, monkeypatch, swap):
    planned = _jailed(monkeypatch, host["workdir"])
    private = os.path.join(host["workspace"], "private")
    os.mkdir(private)
    with open(os.path.join(private, "sales.csv"), "w") as stream:
        stream.write("private\n")
    sales = named = os.path.join(host["data"], "sales.csv")
    if swap == "link":
        named = os.path.join(host["data"], "latest.csv")
        os.symlink(sales, named)
    approval = _card(monkeypatch, "terminal", f"cat {named}")
    assert approval.card() == {"read": [sales], "write": []}
    if swap == "folder":
        os.rename(host["data"], host["data"] + ".old")
        os.symlink(private, host["data"])
    else:
        os.remove(named)
        os.symlink(os.path.join(private, "sales.csv"), named)
    tools._bash_exec(f"cat {named}", None, 60, _SESSION, host_access_approved = approval)
    assert _grants(planned) == [("auto", (sales,) if swap == "link" else (), ())]


def test_a_folder_replaced_by_a_file_after_the_card_is_not_granted(host, monkeypatch):
    reports = os.path.join(host["data"], "reports")
    os.mkdir(reports)
    approval = _card(monkeypatch, "terminal", f"echo x > {reports}/out.csv")
    assert approval.grants() == ((), (reports,), ())
    os.rmdir(reports)
    with open(reports, "w") as stream:
        stream.write("x")
    assert approval.grants() == ((), (), (reports,))


@pytest.mark.parametrize("scoped", [True, False])
@pytest.mark.parametrize("raises", [True, False])
def test_only_a_card_that_promised_the_sandbox_stops_when_it_is_gone(
    host, monkeypatch, scoped, raises
):
    sales = os.path.join(host["data"], "sales.csv")
    call = ("terminal", f"cat {sales}")
    approval = _card(monkeypatch, *call) if scoped else True
    host["workdir"].mkdir()

    def gone(plan):
        if raises:
            raise os_sandbox.SandboxUnavailableError("gone")
        return tools._software_safeguards_launch(plan, "gone")

    monkeypatch.setattr(os_sandbox, "prepare_tool_launch", gone)
    plan = ToolLaunchPlan(
        argv = ("true",), workdir = str(host["workdir"]), env = {}, execution_kind = "terminal"
    )
    if scoped:
        with pytest.raises(os_sandbox.SandboxBuildError, match = "Call the tool again"):
            tools._prepare_tool_launch(plan, host_access_approved = approval, host_paths = call)
        monkeypatch.undo()
        assert os_sandbox.cached_tool_isolation("terminal") is False
    else:
        prepared = tools._prepare_tool_launch(plan, host_access_approved = True, host_paths = call)
        assert prepared.backend == "software-safeguards"
