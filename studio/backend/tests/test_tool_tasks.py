# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import os
import re
import sys
import threading
import time
import uuid
from pathlib import Path

import pytest

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from core.inference import tool_tasks  # noqa: E402
from core.inference.tools import LaterRoom, execute_tool  # noqa: E402

posix_only = pytest.mark.skipif(sys.platform == "win32", reason = "POSIX shell commands")


@pytest.fixture
def thread_id():
    tid = f"test-bg-{uuid.uuid4().hex[:10]}"
    yield tid
    tool_tasks.stop_threads([tid], by = "chat_deleted")
    for task in tool_tasks.thread_tasks(tid):
        task.done.wait(10)


def _run(
    name,
    arguments,
    thread_id,
    *,
    timeout = 2,
    cancel_event = None,
    background = True,
    session_id = None,
    result_budget_tokens = None,
):
    """Like stream_tool_execution: the worker thread ends when the tool returns."""
    out: dict = {}

    def target():
        out["result"] = execute_tool(
            name,
            arguments,
            cancel_event = cancel_event,
            timeout = timeout,
            thread_id = thread_id,
            session_id = session_id,
            result_budget_tokens = result_budget_tokens,
            disable_sandbox = True,
            background_tasks = background,
        )

    worker = threading.Thread(target = target)
    started = time.monotonic()
    worker.start()
    worker.join(120)
    return out["result"], time.monotonic() - started


def _label(result):
    match = re.search(r"as task (bg-[a-z0-9]{8})", result)
    assert match, result
    return match.group(1)


def _task(thread_id, label):
    task = tool_tasks.find_task(thread_id, label)
    assert task is not None
    return task


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    if not os.path.isdir("/proc/self"):
        return True
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return stat.rsplit(")", 1)[1].split()[0] not in ("Z", "X", "x")


@pytest.mark.parametrize("empty", [0, "", None])
def test_an_option_sent_empty_has_its_default(empty):
    assert tool_tasks._int_arg(empty, 40, 1, 200) == 40


@posix_only
def test_fast_call_returns_its_normal_result(thread_id):
    result, _ = _run("terminal", {"command": "echo hello"}, thread_id, timeout = 30)
    assert result.strip() == "hello"
    assert tool_tasks.thread_tasks(thread_id) == []


@posix_only
def test_long_call_moves_to_background_and_keeps_running(thread_id):
    command = "for i in 1 2 3 4 5 6; do echo line $i; sleep 0.5; done; echo finished"
    result, elapsed = _run("terminal", {"command": command}, thread_id, timeout = 1)
    assert elapsed < 2.5
    label = _label(result)
    assert "Still running after 1 second" in result
    assert "Do not start it again" in result
    assert "line 1" in result
    # The launching worker thread has ended; the process must not have died with it.
    task = _task(thread_id, label)
    assert task.running()
    status = execute_tool("background_task", {"task_id": label}, thread_id = thread_id)
    assert status.startswith(f"Task {label} (terminal)")
    assert "State: running" in status
    waited = execute_tool(
        "background_task",
        {"task_id": label, "action": "wait", "wait_seconds": 20},
        thread_id = thread_id,
    )
    assert "finished after" in waited and "exit code 0" in waited
    assert waited.rstrip().endswith("finished")


@posix_only
@pytest.mark.parametrize("command, asked", [("echo hello", 0), ("sleep 3", 1)])
def test_a_task_that_outlives_its_call_keeps_the_room_of_that_call(thread_id, command, asked):
    calls = []
    room = LaterRoom(2048, lambda: calls.append(1) or 4096)
    result, _ = _run(
        "terminal", {"command": command}, thread_id, timeout = 1, result_budget_tokens = room
    )
    # The chat goes on, so the room would be that of a later prompt.
    assert len(calls) == asked, result


@posix_only
def test_nonzero_exit_is_reported(thread_id):
    result, _ = _run("terminal", {"command": "sleep 1.5; echo bad; exit 3"}, thread_id, timeout = 1)
    label = _label(result)
    _task(thread_id, label).done.wait(10)
    status = execute_tool("background_task", {"task_id": label}, thread_id = thread_id)
    assert "exit code 3" in status
    assert "bad" in status


@posix_only
def test_wait_links_the_original_output(thread_id, tmp_path, monkeypatch):
    from core.inference import tools

    monkeypatch.setattr(tools, "_get_workdir", lambda *_: str(tmp_path))
    result, _ = _run(
        "terminal",
        {"command": "sleep 1.5; echo FIRST; seq 30000; echo LAST"},
        thread_id,
        session_id = thread_id,
        timeout = 1,
        result_budget_tokens = 700,
    )
    task = _task(thread_id, _label(result))
    assert task.done.wait(10)
    status = execute_tool(
        "background_task", {"task_id": task.label}, thread_id = thread_id, result_budget_tokens = 700
    )
    link = re.search(r"\.unsloth_tool_output/\w+\.txt", status)
    assert link and link[0] in task.result
    saved = (tmp_path / link[0]).read_text()
    assert "FIRST" in saved and "LAST" in saved


@posix_only
def test_a_sandbox_limit_note_survives_the_handoff(thread_id, monkeypatch):
    from core.inference import tools

    note = "Stopped: this call used more than the 8 GB sandbox memory limit (Settings > Security > Memory limit).\n"
    monkeypatch.setattr(
        tools, "_memory_exceeded_note", lambda proc: note if proc.returncode else ""
    )
    result, _ = _run("terminal", {"command": "sleep 1.5; exit 137"}, thread_id, timeout = 1)
    task = _task(thread_id, _label(result))
    task.done.wait(10)
    status = execute_tool("background_task", {"task_id": task.label}, thread_id = thread_id)
    assert note.strip() in status
    assert task.public()["note"] == note.strip()


@posix_only
def test_python_call_moves_to_background(thread_id):
    code = (
        "import time\nfor i in range(4):\n    print('tick', i, flush=True)\n    time.sleep(0.5)\n"
    )
    result, _ = _run("python", {"code": code}, thread_id, timeout = 1)
    label = _label(result)
    task = _task(thread_id, label)
    assert task.kind == "python"
    task.done.wait(15)
    assert task.state == "finished" and task.exit_code == 0
    assert "tick 3" in tool_tasks.status_text(task, 10)


@posix_only
def test_explicit_background_returns_after_the_grace(thread_id, monkeypatch):
    monkeypatch.setattr(tool_tasks, "EXPLICIT_GRACE_S", 0.5)
    result, elapsed = _run(
        "terminal",
        {"command": "echo up; sleep 30", "background": True},
        thread_id,
        timeout = 600,
    )
    assert elapsed < 5
    assert "Started in the background as task" in result
    assert "up" in result


@posix_only
def test_explicit_background_that_ends_quickly_returns_normally(thread_id, monkeypatch):
    monkeypatch.setattr(tool_tasks, "EXPLICIT_GRACE_S", 3.0)
    result, _ = _run(
        "terminal", {"command": "echo quick", "background": True}, thread_id, timeout = 600
    )
    assert result.strip() == "quick"
    assert tool_tasks.thread_tasks(thread_id) == []


@posix_only
def test_turn_cancel_before_handoff_cancels_after_handoff_does_not(thread_id):
    cancel = threading.Event()
    threading.Timer(0.5, cancel.set).start()
    result, _ = _run(
        "terminal", {"command": "sleep 20; echo never"}, thread_id, timeout = 5, cancel_event = cancel
    )
    assert result.startswith("Execution cancelled.")
    assert tool_tasks.thread_tasks(thread_id) == []

    cancel = threading.Event()
    result, _ = _run(
        "terminal",
        {"command": "echo a; sleep 3; echo b"},
        thread_id,
        timeout = 1,
        cancel_event = cancel,
    )
    label = _label(result)
    cancel.set()  # the reply is stopped after the handoff
    task = _task(thread_id, label)
    task.done.wait(10)
    assert task.state == "finished" and task.exit_code == 0


@posix_only
def test_stop_kills_the_whole_process_group(thread_id, tmp_path):
    pidfile = tmp_path / "child.pid"
    command = f"sleep 1000 & echo $! > {pidfile}; echo started; wait"
    result, _ = _run("terminal", {"command": command}, thread_id, timeout = 1)
    label = _label(result)
    deadline = time.monotonic() + 5
    while not pidfile.exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    child = int(pidfile.read_text())
    assert _pid_alive(child)
    stopped = execute_tool(
        "background_task", {"task_id": label, "action": "stop"}, thread_id = thread_id
    )
    assert stopped.startswith(f"Stopped task {label}")
    assert "stopped by you" in stopped
    deadline = time.monotonic() + 5
    while _pid_alive(child) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _pid_alive(child)


@posix_only
def test_per_chat_cap(thread_id, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_BACKGROUND_TASKS_PER_CHAT", "1")
    monkeypatch.setattr(tool_tasks, "EXPLICIT_GRACE_S", 0.5)
    first, _ = _run("terminal", {"command": "echo one; sleep 20"}, thread_id, timeout = 1)
    _label(first)
    refused, _ = _run(
        "terminal", {"command": "echo two; sleep 20", "background": True}, thread_id, timeout = 1
    )
    assert refused.startswith("Not started: this chat already has the most background tasks")
    assert "two" not in refused  # refused before launch, so nothing ran
    killed, _ = _run("terminal", {"command": "echo three; sleep 20"}, thread_id, timeout = 1)
    assert "Execution timed out after 1 seconds." in killed
    assert "Not moved to the background" in killed


@posix_only
def test_lenient_ids_list_and_errors(thread_id):
    result, _ = _run(
        "terminal", {"command": "while true; do echo y; sleep 0.1; done"}, thread_id, timeout = 1
    )
    label = _label(result)
    short = label.removeprefix("bg-")
    for ref in (label, short, f"task {label}", f"#{short}", label.upper()):
        assert execute_tool("background_task", {"task_id": ref}, thread_id = thread_id).startswith(
            f"Task {label}"
        ), ref
    # One task: the id can be left out.
    assert execute_tool("background_task", {}, thread_id = thread_id).startswith(f"Task {label}")
    missing = execute_tool("background_task", {"task_id": "bg-zzzzzzzz"}, thread_id = thread_id)
    assert missing.startswith('Error: there is no background task "bg-zzzzzzzz"')
    assert label in missing
    assert execute_tool("background_task", {"action": "list"}, thread_id = thread_id).startswith(
        "Background tasks in this chat:"
    )
    assert execute_tool("background_task", {"action": "jump"}, thread_id = thread_id).startswith(
        "Error"
    )


def test_a_bare_id_that_starts_with_bg_still_names_its_task():
    for ref in ("bg-bgaxbdjy", "bgaxbdjy", "#bgaxbdjy", "task bgaxbdjy", "BGAXBDJY"):
        assert tool_tasks._label_key(ref) == tool_tasks._label_key("bg-bgaxbdjy"), ref


@posix_only
def test_a_background_flood_is_read_at_the_paced_rate(thread_id):
    result, _ = _run("terminal", {"command": "yes abcdefghij"}, thread_id, timeout = 1)
    task = _task(thread_id, _label(result))
    time.sleep(0.5)
    start_chars, started = task.total_chars, time.monotonic()
    time.sleep(2.0)
    rate = (task.total_chars - start_chars) / (time.monotonic() - started)
    assert rate <= tool_tasks._BACKGROUND_READ_RATE * 1.3
    assert rate > 0
    assert task.stop("model") and task.done.wait(10)


@posix_only
def test_tasks_are_scoped_to_their_chat(thread_id):
    result, _ = _run("terminal", {"command": "echo z; sleep 20"}, thread_id, timeout = 1)
    label = _label(result)
    other = f"{thread_id}-other"
    assert tool_tasks.find_task(other, label) is None
    reply = execute_tool("background_task", {"task_id": label, "action": "stop"}, thread_id = other)
    assert reply.startswith("Error")
    assert _task(thread_id, label).running()


@posix_only
def test_stop_threads_stops_a_deleted_chats_tasks(thread_id):
    result, _ = _run("terminal", {"command": "echo d; sleep 20"}, thread_id, timeout = 1)
    task = _task(thread_id, _label(result))
    assert tool_tasks.stop_threads([thread_id]) == 1
    assert task.done.wait(10)
    assert task.state == "stopped" and task.stopped_by == "chat_deleted"


@posix_only
def test_without_the_flag_the_call_is_stopped_as_before(thread_id):
    result, _ = _run(
        "terminal", {"command": "echo old; sleep 20"}, thread_id, timeout = 1, background = False
    )
    assert "Execution timed out after 1 seconds." in result
    assert tool_tasks.thread_tasks(thread_id) == []


@posix_only
def test_without_a_limit_nothing_moves(thread_id):
    result, _ = _run("terminal", {"command": "sleep 1.5; echo slow"}, thread_id, timeout = None)
    assert result.strip() == "slow"
    assert tool_tasks.thread_tasks(thread_id) == []


def test_with_background_tools_adds_schema_without_mutating():
    from core.inference.tools import PYTHON_TOOL, TERMINAL_TOOL, WEB_SEARCH_TOOL

    tools = [PYTHON_TOOL, TERMINAL_TOOL, WEB_SEARCH_TOOL]
    before = repr(tools)
    out = tool_tasks.with_background_tools(tools)
    assert repr(tools) == before
    names = [t["function"]["name"] for t in out]
    assert names[-1] == "background_task"
    for tool in out[:2]:
        assert "background" in tool["function"]["parameters"]["properties"]
    assert "background" not in PYTHON_TOOL["function"]["parameters"]["properties"]
    assert tool_tasks.offers_background_tasks(out)
    assert not tool_tasks.offers_background_tasks(tools)
    assert tool_tasks.with_background_tools([WEB_SEARCH_TOOL]) == [WEB_SEARCH_TOOL]


def test_background_task_needs_no_approval_and_is_never_deduplicated():
    from core.inference.tool_facts import repeatable
    from core.inference.tools import is_always_safe_tool, never_needs_approval

    assert never_needs_approval("background_task")
    assert is_always_safe_tool("background_task")
    assert repeatable("background_task")


def test_a_stop_quoted_in_prose_is_not_run():
    from core.inference.tool_call_parser import parse_tool_calls_from_text
    text = 'To stop it later: background_task[ARGS]{"action": "stop"}'
    for enabled in (None, {"background_task", "terminal"}):
        assert parse_tool_calls_from_text(text, enabled_tool_names = enabled) == []


def test_a_read_after_a_background_task_check_runs_again():
    from core.inference.tool_loop_controller import ToolLoopController

    def call(name, arguments):
        return {
            "id": "call_0",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }

    tools = [
        {"type": "function", "function": {"name": name}}
        for name in ("terminal", tool_tasks.BACKGROUND_TASK_TOOL_NAME)
    ]
    controller = ToolLoopController(tools = tools)
    read = call("terminal", {"command": "cat result.txt"})
    wait = call(tool_tasks.BACKGROUND_TASK_TOOL_NAME, {"task_id": "bg-k3f9q2mx", "action": "wait"})
    controller.record_result(controller.prepare_call(read), "partial")
    assert controller.prepare_call(read).action == "duplicate"
    controller.record_result(controller.prepare_call(wait), "State: finished after 2 minutes")
    assert controller.prepare_call(read).action == "execute"


def test_format_duration():
    assert tool_tasks.format_duration(1) == "1 second"
    assert tool_tasks.format_duration(45) == "45 seconds"
    assert tool_tasks.format_duration(600) == "10 minutes"
    assert tool_tasks.format_duration(3900) == "1 h 5 min"


@posix_only
def test_deleting_a_chat_leaves_another_accounts_task_alone(thread_id):
    # Thread ids are client-chosen, so another account can name the same one.
    result, _ = _run("terminal", {"command": "echo mine; sleep 20"}, thread_id, timeout = 1)
    task = _task(thread_id, _label(result))
    assert tool_tasks.stop_threads([thread_id], account_id = "someone-else") == 0
    assert task.running() and tool_tasks.find_task(thread_id, task.label) is task
    assert tool_tasks.stop_threads([thread_id]) == 1
    assert task.done.wait(10) and task.stopped_by == "chat_deleted"


@posix_only
def test_a_running_task_keeps_its_folder_busy_and_claims_no_files(thread_id):
    from core.inference import tools

    result, _ = _run(
        "terminal",
        {"command": "sleep 1.5; echo built > build-report.txt; sleep 20"},
        thread_id,
        timeout = 1,
        session_id = thread_id,
    )
    task = _task(thread_id, _label(result))
    workdir = tools._get_workdir(thread_id)
    with tools._calls_lock:
        assert workdir in tools._workdir_calls  # rewind sees an active writer
    # The task writes build-report.txt while this call runs: it must not be credited to it.
    other, _ = _run("terminal", {"command": "sleep 2"}, thread_id, timeout = 30, session_id = thread_id)
    assert "__FILES__" not in other
    task.stop("model")
    assert task.done.wait(10)
    with tools._calls_lock:
        assert workdir not in tools._workdir_calls
    after, _ = _run(
        "terminal", {"command": "echo x > later.txt"}, thread_id, timeout = 30, session_id = thread_id
    )
    assert "__FILES__" in after and "later.txt" in after


def test_a_call_keeps_its_folder_when_another_one_starts(thread_id, monkeypatch):
    from core.inference import tools

    class _DroppedAtOnce(dict):
        def __setitem__(self, key, value):
            super().__setitem__(key, value)
            self.pop(key)  # what a call that started meanwhile does before it makes the folder

    monkeypatch.setattr(tools, "_workdirs", _DroppedAtOnce())
    for session in (None, thread_id):
        assert os.path.isdir(tools._get_workdir(session))


def test_calls_starting_together_share_one_folder_in_a_chosen_root(tmp_path, monkeypatch):
    from core.inference import tools

    monkeypatch.setenv("UNSLOTH_STUDIO_SANDBOX_HOME", str(tmp_path))
    monkeypatch.setattr(tools, "_workdirs", {})
    claim, claiming, second_done = tools._claim_sandbox, threading.Event(), threading.Event()

    def slow_claim(workdir, name):
        if not claiming.is_set():
            claiming.set()
            second_done.wait(0.5)  # the folder exists, its marker does not yet
        return claim(workdir, name)

    monkeypatch.setattr(tools, "_claim_sandbox", slow_claim)
    folders = []
    first = threading.Thread(target = lambda: folders.append(tools._get_workdir(None)))
    first.start()
    assert claiming.wait(10)
    folders.append(tools._get_workdir(None))
    second_done.set()
    first.join(10)
    assert folders == [str(tmp_path / "_default")] * 2


@posix_only
def test_calls_reaching_the_limit_together_respect_the_cap(thread_id, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_BACKGROUND_TASKS_PER_CHAT", "1")
    results: list = []

    def one(i):
        results.append(
            _run("terminal", {"command": f"echo r{i}; sleep 20"}, thread_id, timeout = 1)[0]
        )

    workers = [threading.Thread(target = one, args = (i,)) for i in range(3)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(60)
    moved = [r for r in results if "moved to the background as task" in r]
    refused = [r for r in results if "Not moved to the background" in r]
    assert len(moved) == 1 and len(refused) == 2, results
    assert all("Execution timed out after 1 seconds." in r for r in refused)
    assert sum(1 for t in tool_tasks.thread_tasks(thread_id) if t.running()) == 1


@posix_only
def test_ended_records_expire_in_every_chat_and_go_with_their_chat(thread_id, monkeypatch):
    result, _ = _run("terminal", {"command": "echo a; sleep 1.5"}, thread_id, timeout = 1)
    task = _task(thread_id, _label(result))
    assert task.done.wait(10)
    # Expiry is enforced on any lookup, not only when another task of this chat ends.
    monkeypatch.setattr(tool_tasks, "_KEEP_FINISHED_S", 0)
    tool_tasks.thread_tasks(f"{thread_id}-elsewhere")
    assert tool_tasks.get_task(task.uid) is None
    monkeypatch.undo()

    result, _ = _run("terminal", {"command": "echo b; sleep 20"}, thread_id, timeout = 1)
    running = _task(thread_id, _label(result))
    result, _ = _run("terminal", {"command": "echo c; sleep 1.5"}, thread_id, timeout = 1)
    ended = _task(thread_id, _label(result))
    assert ended.done.wait(10)
    tool_tasks.stop_threads([thread_id])
    assert tool_tasks.get_task(ended.uid) is None
    assert running.done.wait(10)
    assert tool_tasks.get_task(running.uid) is None  # a running one when it has ended


_DENSE = "import secrets, time\nfor i in range(40):\n    print(secrets.token_hex(400), flush=True)\ntime.sleep(20)\n"


def test_the_off_switch_also_hides_the_tools(monkeypatch):
    from core.inference.tools import PYTHON_TOOL, TERMINAL_TOOL

    tools = [PYTHON_TOOL, TERMINAL_TOOL]
    monkeypatch.setenv("UNSLOTH_STUDIO_DISABLE_BACKGROUND_TASKS", "1")
    assert tool_tasks.with_background_tools(tools) is tools
    assert not tool_tasks.offers_background_tasks(tool_tasks.with_background_tools(tools))


def _fits(text, budget):
    """Measured as the executor measures a timed-out result, on what the model is shown."""
    from core.inference import tools

    cut = [i for i in (text.find("\n__FILES__:"), text.find("\n__IMAGES__:")) if i != -1]
    body = text[: min(cut)] if cut else text
    token = tools._REQUEST_RESULT_BUDGET.set(budget)
    try:
        cost = tools._text_token_cost(body, tools._window_context_tokens())
        return cost + tools._appended_by_the_loop(body) <= budget
    finally:
        tools._REQUEST_RESULT_BUDGET.reset(token)


@posix_only
def test_every_return_path_fits_the_result_budget(thread_id, monkeypatch):
    budget = 100
    moved, _ = _run("python", {"code": _DENSE}, thread_id, timeout = 1, result_budget_tokens = budget)
    _label(moved)
    assert _fits(moved, budget), moved
    assert (
        "Do not start it again.\n- See its progress: background_task" in moved
    )  # the card's anchor
    monkeypatch.setenv("UNSLOTH_STUDIO_BACKGROUND_TASKS_PER_CHAT", "1")
    monkeypatch.setattr(tool_tasks, "has_room", lambda _thread: True)  # reach the handoff itself
    refused, _ = _run(
        "python", {"code": _DENSE + "# b\n"}, thread_id, timeout = 1, result_budget_tokens = budget
    )
    assert "Execution timed out after 1 seconds." in refused
    assert _fits(refused, budget), refused
    monkeypatch.setattr(tool_tasks, "has_room", lambda _thread: False)
    explicit, _ = _run(
        "terminal",
        {"command": "echo x; sleep 20", "background": True},
        thread_id,
        timeout = 600,
        result_budget_tokens = budget,
    )
    assert explicit.startswith("Not started") and _fits(explicit, budget), explicit


@posix_only
def test_no_room_for_even_the_smallest_notice_stops_the_call_as_before(thread_id):
    result, _ = _run("python", {"code": _DENSE}, thread_id, timeout = 1, result_budget_tokens = 12)
    assert "background" not in result
    assert "Execution timed out after 1 seconds." in result
    assert tool_tasks.thread_tasks(thread_id) == []


@posix_only
def test_a_stop_during_the_handoff_decision_wins(thread_id, monkeypatch):
    from core.inference import tools

    cancel = threading.Event()
    measure = tools._model_text_fits

    def slow_measure(text):
        cancel.set()  # the user presses Stop while the notice is being measured
        return measure(text)

    monkeypatch.setattr(tools, "_model_text_fits", slow_measure)
    result, _ = _run(
        "terminal", {"command": "echo racing; sleep 20"}, thread_id, timeout = 1, cancel_event = cancel
    )
    assert "background" not in result
    assert tool_tasks.thread_tasks(thread_id) == []


@posix_only
def test_a_call_refused_at_the_handoff_matches_an_ordinary_timeout(thread_id, monkeypatch):
    command = "echo FIRST-LINE; yes 'filler line for the log' | head -c 400000; sleep 20"
    ordinary, _ = _run(
        "terminal",
        {"command": command},
        thread_id,
        timeout = 1,
        background = False,
        session_id = thread_id,
    )
    monkeypatch.setenv("UNSLOTH_STUDIO_BACKGROUND_TASKS_PER_CHAT", "1")
    monkeypatch.setattr(tool_tasks, "has_room", lambda _thread: True)
    holder, _ = _run(
        "terminal", {"command": "echo hold; sleep 30"}, thread_id, timeout = 1, session_id = thread_id
    )
    _label(holder)
    refused, _ = _run(
        "terminal", {"command": command + " # 2"}, thread_id, timeout = 1, session_id = thread_id
    )
    assert "Not moved to the background" in refused
    for marker in ("FIRST-LINE", "Execution timed out after 1 seconds.", "saved to"):
        assert (marker in ordinary) and (marker in refused), (
            marker,
            ordinary[-300:],
            refused[-400:],
        )


def test_labels_are_reserved_when_drawn_and_never_reused(monkeypatch):
    import itertools

    # The same candidate is drawn twice, as two handoffs at once could.
    draws = itertools.chain("a" * 8, "a" * 8, "b" * 8)
    monkeypatch.setattr(tool_tasks.secrets, "choice", lambda _alphabet: next(draws))
    monkeypatch.setattr(tool_tasks, "_issued_labels", set())
    first = tool_tasks._new_label()
    second = tool_tasks._new_label()
    assert first == "bg-aaaaaaaa" and second == "bg-bbbbbbbb"


@posix_only
@pytest.mark.parametrize("decision", ["moved", "cap", "room"])
@pytest.mark.parametrize("code, expected", [(0, "finished"), (7, "Exit code 7:\nfinished")])
def test_a_call_that_ends_during_the_handoff_decision_returns_its_result(
    thread_id, monkeypatch, code, expected, decision
):
    from core.inference import tools

    budget = None
    if decision == "cap":
        monkeypatch.setenv("UNSLOTH_STUDIO_BACKGROUND_TASKS_PER_CHAT", "1")
        holder, _ = _run("terminal", {"command": "echo hold; sleep 30"}, thread_id, timeout = 1)
        _label(holder)
    elif decision == "room":
        budget = 24  # too small for even the smallest notice
    measure = tools._model_text_fits

    def slow_measure(text):
        time.sleep(1.5)  # the process exits and writes its file meanwhile
        return measure(text)

    monkeypatch.setattr(tools, "_model_text_fits", slow_measure)
    result, _ = _run(
        "terminal",
        {"command": f"sleep 1.2; echo built > report.txt; echo finished; exit {code}"},
        thread_id,
        timeout = 1,
        session_id = thread_id,
        result_budget_tokens = budget,
    )
    body, envelope = tools._split_ui_envelope(result)
    assert body.strip() == expected, result
    assert "report.txt" in envelope
    assert sum(1 for t in tool_tasks.thread_tasks(thread_id) if "report.txt" in t.command) == 0


@posix_only
def test_a_detached_helper_holding_stdout_does_not_hold_the_reply(thread_id, monkeypatch, tmp_path):
    """The leader exits during the handoff decision; a helper in its own session keeps stdout."""
    from core.inference import tools

    measure = tools._model_text_fits

    def slow_measure(text):
        time.sleep(1.5)
        return measure(text)

    monkeypatch.setattr(tools, "_model_text_fits", slow_measure)
    pidfile = tmp_path / "helper.pid"
    # Python's start_new_session, because macOS does not ship the setsid utility.
    launcher = tmp_path / "helper.py"
    launcher.write_text(
        "import subprocess, sys\n"
        "helper = subprocess.Popen(['sleep', '40'], start_new_session=True)\n"
        "open(sys.argv[1], 'w').write(str(helper.pid))\n"
    )
    command = f"sleep 1.2; '{sys.executable}' '{launcher}' '{pidfile}'; echo finished; exit 7"
    try:
        result, elapsed = _run("terminal", {"command": command}, thread_id, timeout = 1)
        assert result.strip() == "Exit code 7:\nfinished", result
        assert elapsed < 20, elapsed  # bounded by the drain caps, not by the helper's 40 s
    finally:
        if pidfile.exists():
            try:
                os.kill(int(pidfile.read_text()), 9)
            except (ProcessLookupError, ValueError):
                pass


@posix_only
def test_a_detached_helper_does_not_keep_a_finished_task_running(thread_id, tmp_path):
    pidfile = tmp_path / "helper.pid"
    launcher = tmp_path / "helper.py"
    launcher.write_text(
        "import subprocess, sys\n"
        "helper = subprocess.Popen(['sleep', '40'], start_new_session=True)\n"
        "open(sys.argv[1], 'w').write(str(helper.pid))\n"
    )
    command = f"sleep 1.5; '{sys.executable}' '{launcher}' '{pidfile}'; echo finished"
    try:
        result, _ = _run("terminal", {"command": command}, thread_id, timeout = 1)
        task = _task(thread_id, _label(result))
        assert task.done.wait(20)  # bounded by the drain caps, not by the helper's 40 s
        assert (task.state, task.exit_code) == ("finished", 0)
    finally:
        if pidfile.exists():
            try:
                os.kill(int(pidfile.read_text()), 9)
            except (ProcessLookupError, ValueError):
                pass


@posix_only
def test_a_running_command_is_not_started_twice(thread_id, monkeypatch):
    # Longer than the stored preview, so only the whole-source digest can match it.
    code = "# " + "x" * 4500 + "\nprint('job', flush=True)\nimport time\ntime.sleep(20)\n"
    first, _ = _run("python", {"code": code}, thread_id, timeout = 1)
    label = _label(first)
    again, _ = _run("python", {"code": code}, thread_id, timeout = 1)
    assert (
        again.startswith("Not started: the same python call is already running") and label in again
    )
    # Under Max nothing moves, yet a retry must not launch a second copy.
    again, _ = _run("python", {"code": code}, thread_id, timeout = None)
    assert label in again
    # In a nearly full chat the reply shrinks, but the id survives.
    for budget in (6, 32):
        again, _ = _run("python", {"code": code}, thread_id, timeout = 1, result_budget_tokens = budget)
        assert label in again and (again == label or _fits(again, budget)), (budget, again)
    assert sum(1 for t in tool_tasks.thread_tasks(thread_id) if t.running()) == 1


@posix_only
def test_a_call_refused_at_the_handoff_keeps_its_file_chips(thread_id, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_BACKGROUND_TASKS_MAX", "1")
    other = f"{thread_id}-b"
    results: dict = {}

    def one(tid):
        results[tid] = _run(
            "terminal",
            {"command": "echo built > report.txt; sleep 20"},
            tid,
            timeout = 1,
            session_id = tid,
        )[0]

    try:
        workers = [threading.Thread(target = one, args = (tid,)) for tid in (thread_id, other)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(60)
        refused = [r for r in results.values() if "Not moved to the background" in r]
        assert len(refused) == 1, results
        assert "__FILES__" in refused[0] and "report.txt" in refused[0]
    finally:
        tool_tasks.stop_threads([other])


def _tail_of_whole_ring(task, lines, max_chars):
    text = tool_tasks._ANSI_RE.sub("", "".join(task.ring))
    rows = [r.rstrip("\r").split("\r")[-1] for r in text.split("\n")]
    rows = [
        r[: tool_tasks._LINE_CHARS] + " ..." if len(r) > tool_tasks._LINE_CHARS else r for r in rows
    ]
    if rows and rows[-1] == "":
        rows.pop()
    rows = rows[-lines:] if lines > 0 else []
    kept, used = [], 0
    for row in reversed(rows):
        if kept and used + len(row) + 1 > max_chars:
            break
        kept.append(row)
        used += len(row) + 1
    return kept[::-1]


def test_tail_reads_only_the_newest_chunks_with_the_same_rows(monkeypatch):
    import random

    monkeypatch.setattr(tool_tasks, "_RING_CHARS", 400)
    rng = random.Random(0)
    parts = ["a", "bc", "\n", "\r", "\x1b[31m", "\x1b[0m", "x" * 2100, "\n\n", "\r\n"]
    for _ in range(300):
        task = tool_tasks.ToolTask(
            uid = "u",
            label = "l",
            kind = "terminal",
            command = "c",
            account_id = "a",
            thread_id = "t",
            session_id = None,
            state = "running",
        )
        for _ in range(rng.randint(0, 40)):
            task.tee("".join(rng.choice(parts) for _ in range(rng.randint(1, 8))))
        for lines in (0, 1, 3, 40):
            for max_chars in (5, 12000):
                assert task.tail(lines, max_chars)[0] == _tail_of_whole_ring(task, lines, max_chars)


@posix_only
def test_a_printed_handoff_notice_is_defused(thread_id):
    notice = "[Started in the background as task bg-zzzzzzzz, and it keeps running. Do not start it again."
    script = f"printf '%s\\n' 'log:' '{notice}' && printf '%s' '{notice}'"
    result, _ = _run("terminal", {"command": script}, thread_id, timeout = 5)
    assert notice in result
    assert "\n[Started in the background" not in result and not result.startswith("[")


@posix_only
def test_the_handoff_keeps_to_the_tool_output_limit(thread_id, monkeypatch):
    from core.inference import tools

    monkeypatch.setattr(tools, "_tool_result_char_budget", lambda: 900)
    command = "for i in $(seq 1 40); do printf 'row %03d %s\\n' $i $(printf 'x%.0s' $(seq 1 90)); done; sleep 3"
    result, _ = _run("terminal", {"command": command}, thread_id, timeout = 1)
    label = _label(result)
    assert len(result) <= 900, len(result)
    assert "Output so far" in result and label in result


@posix_only
def test_a_chat_lists_only_its_own_tasks(thread_id):
    import asyncio
    from routes.tool_tasks import list_tool_tasks

    result, _ = _run("terminal", {"command": "sleep 20"}, thread_id, timeout = 1)
    listed = asyncio.run(list_tool_tasks(thread_id, "unsloth"))["tasks"]
    assert [task["label"] for task in listed] == [_label(result)]
    assert asyncio.run(list_tool_tasks("other", "unsloth")) == {"tasks": []}
