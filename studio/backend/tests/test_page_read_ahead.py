# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Images or Video page reads the last model's files into the file cache, and gives way to everything else."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import types

import pytest

from core.inference import page_read_ahead as pra
from utils import host_memory, torch_warmup

MIB = 1 << 20


def _fresh():
    """The module as a new server has it."""
    return (
        ("_latest", None),
        ("_reader", None),
        ("_said", set()),
    )


@pytest.fixture
def studio(monkeypatch, tmp_path):
    monkeypatch.delenv(pra.ENV, raising = False)
    monkeypatch.setattr(pra.sys, "platform", "linux")
    for name, value in _fresh():
        monkeypatch.setattr(pra, name, value)
    monkeypatch.setattr(
        pra, "_record_path", lambda kind, account: tmp_path / "cache" / f"{kind}-{account}.json"
    )
    monkeypatch.setattr(pra, "_MIN_BYTES", 1)
    monkeypatch.setattr(pra, "_BLOCK_BYTES", MIB)
    monkeypatch.setattr(pra, "_on_battery", lambda: False)
    monkeypatch.setattr(pra, "_drive_is_fast", lambda path: True)
    monkeypatch.setattr(pra, "_chat_needs_the_pc", lambda: False)
    monkeypatch.setattr(pra, "_training_needs_the_pc", lambda: False)
    monkeypatch.setattr(pra, "_RAM_BYTES_PER_S", 1 << 60)  # nothing counts as RAM
    monkeypatch.setattr(pra, "_lowest_priority", lambda: None)
    monkeypatch.setattr(host_memory, "usable_host_ram_mib", lambda: 65536)
    from core.inference import diffusion_fast_load as fast

    monkeypatch.setattr(fast, "_residency_map", lambda path: None)  # nothing is cached
    files = []
    for name, size in (("dit.safetensors", 5), ("te.safetensors", 3)):
        path = tmp_path / name
        path.write_bytes(b"x" * (size * MIB))
        files.append(str(path))
    return files


def _restart(monkeypatch):
    for name, value in _fresh():
        monkeypatch.setattr(pra, name, value)


def _load(files, kind = "images"):
    pra.load_started(kind)
    pra.note(files)
    pra.loaded(kind)


def _open(kind = "images"):
    assert pra.page_opened(kind)
    pra._reader.thread.join(30)
    assert not pra._reader.thread.is_alive()
    return pra._reader


def test_the_next_start_reads_the_files_of_the_last_load(studio, monkeypatch):
    _load(studio)
    assert not pra.page_opened("images")  # this server has loaded already
    _restart(monkeypatch)
    reader = _open()
    assert reader.read_bytes == 8 * MIB and reader.ended == ""
    assert not pra.page_opened("images")  # once per server start


def test_the_pages_keep_their_own_list_and_a_failed_load_keeps_the_old_one(studio, monkeypatch):
    _load(studio[:1])
    pra.load_started("video")
    pra.note(studio)
    assert pra.recorded_files("video") == []  # it never got ready
    assert pra.recorded_files("images") == studio[:1]
    pra.loaded("video")
    assert pra.recorded_files("video") == studio
    # a file the pins read after "loaded"
    late = studio[0] + ".late"
    open(late, "wb").write(b"y")
    pra.note([late, None, late, studio[0], "/not/there"])
    assert pra.recorded_files("video") == [*studio, late]


def test_a_changed_or_deleted_file_is_not_read(studio, monkeypatch):
    _load(studio)
    open(studio[0], "ab").write(b"z")
    assert pra.recorded_files("images") == studio[1:]
    was = os.stat(studio[1])
    os.utime(
        studio[1], ns = (was.st_atime_ns, was.st_mtime_ns + 1_000_000_000)
    )  # same size, written again
    assert pra.recorded_files("images") == []


def test_every_account_reads_its_own_list(studio, monkeypatch):
    who = ["owner"]
    monkeypatch.setattr(pra, "_account_here", lambda: who[0])
    pra.load_started("images")
    who[0] = "someone else"  # the load keeps the account it began for
    pra.note(studio[:1])
    pra.loaded("images")
    assert (
        pra.recorded_files("images") == [] and pra.recorded_files("images", "owner") == studio[:1]
    )
    _restart(monkeypatch)
    assert not pra.page_opened("images")
    assert pra.page_opened("images", None, "owner")
    pra._reader.thread.join(30)


@pytest.mark.parametrize("in_ram", [True, False])
def test_where_nothing_says_what_is_cached_a_warm_file_costs_only_its_first_part(
    studio, monkeypatch, in_ram
):
    monkeypatch.setattr(pra, "_PROBE_BYTES", 2 * MIB)
    monkeypatch.setattr(pra, "_RAM_BYTES_PER_S", 1 if in_ram else 1 << 60)
    _load(studio)
    _restart(monkeypatch)
    reader = _open()
    assert reader.read_bytes == (4 if in_ram else 8) * MIB
    assert reader.cached_files == (2 if in_ram else 0)


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, text, *args):
        self.lines.append(text % args)


def test_one_line_says_what_was_read_or_why_nothing(studio, monkeypatch):
    log = _Log()
    for _ in range(3):
        assert not pra.page_opened("images", log)
    assert len(log.lines) == 1 and "no list of an earlier load" in log.lines[0]
    _load(studio)
    _restart(monkeypatch)
    log.lines.clear()
    monkeypatch.setattr(pra, "_on_battery", lambda: True)
    assert not pra.page_opened("images", log)
    assert log.lines == ["media page: nothing read ahead for images: the computer runs on battery"]
    monkeypatch.setattr(pra, "_on_battery", lambda: False)
    log.lines.clear()
    assert pra.page_opened("images", log)
    pra._reader.thread.join(30)
    assert len(log.lines) == 1 and "2 file(s) of the last model, 0.0 GiB read in" in log.lines[0]


@pytest.mark.parametrize(
    "name, value",
    [
        ("_on_battery", lambda: True),
        ("_chat_needs_the_pc", lambda: True),
        ("_training_needs_the_pc", lambda: True),
        ("enabled", lambda: False),
    ],
)
def test_it_does_not_start(studio, monkeypatch, name, value):
    _load(studio)
    _restart(monkeypatch)
    monkeypatch.setattr(pra, name, value)
    assert not pra.page_opened("images")


def test_a_hard_disk_or_a_network_drive_is_left_alone(studio, monkeypatch):
    _load(studio)
    _restart(monkeypatch)
    monkeypatch.setattr(pra, "_drive_is_fast", lambda path: False)
    reader = _open()
    assert reader.read_bytes == 0 and reader.ended == "not on a local SSD"


def test_an_unreadable_mount_table_or_a_failing_question_counts_as_slow(monkeypatch):
    monkeypatch.setattr(pra.sys, "platform", "linux")
    for kind in ("nfs4", "fuse.s3fs"):
        monkeypatch.setattr(pra, "_linux_mount", lambda path: ("server:/x", kind))
        assert not pra._drive_is_fast("/x")
    monkeypatch.setattr(pra, "_linux_mount", lambda path: 1 / 0)
    assert not pra._drive_is_fast("/x")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux device numbers")
@pytest.mark.parametrize("spins", [True, False])
def test_a_btrfs_file_asks_the_mounted_device(monkeypatch, tmp_path, spins):
    from core.inference import diffusion_fast_load as fast

    monkeypatch.setattr(pra.sys, "platform", "linux")
    monkeypatch.setattr(pra, "_linux_mount", lambda path: ("/dev/null", "btrfs"))
    device = os.stat("/dev/null").st_rdev
    monkeypatch.setattr(fast, "_rotational", lambda number: spins and number == device)
    assert pra._drive_is_fast(str(tmp_path)) is not spins


@pytest.mark.parametrize(
    "free_gib, want",
    [(64, 32), (20, 10), (12, 4), (8, 0), (4, -4)],
)
def test_at_most_half_of_the_free_ram_and_8_gb_stay(monkeypatch, free_gib, want):
    monkeypatch.setattr(host_memory, "usable_host_ram_mib", lambda: free_gib << 10)
    assert pra._room_bytes() == want << 30
    monkeypatch.setattr(host_memory, "usable_host_ram_mib", lambda: None)
    assert pra._room_bytes() == 0


def test_a_list_that_does_not_fit_is_read_from_the_front(studio, monkeypatch):
    _load(studio)
    _restart(monkeypatch)
    monkeypatch.setattr(pra, "_room_bytes", lambda: 6 * MIB)
    reader = _open()
    assert reader.read_bytes == 6 * MIB and "RAM" in reader.ended


def test_a_program_that_takes_ram_meanwhile_ends_it(studio, monkeypatch):
    _load(studio)
    _restart(monkeypatch)
    answers = iter([100 * MIB, 100 * MIB, 0])
    monkeypatch.setattr(pra, "_CHECK_BYTES", 2 * MIB)
    monkeypatch.setattr(pra, "_room_bytes", lambda: next(answers))
    reader = _open()
    assert reader.read_bytes == 4 * MIB and "RAM" in reader.ended


def test_cached_files_are_skipped(studio, monkeypatch):
    from core.inference import diffusion_fast_load as fast

    class _Map:
        def close(self):
            pass

    monkeypatch.setattr(fast, "_residency_map", lambda path: _Map())
    monkeypatch.setattr(fast, "_chunk_resident", lambda mapped, at, want: True)
    _load(studio)
    _restart(monkeypatch)
    assert _open().read_bytes == 0


def _held_reader(monkeypatch, files):
    """A reader that stands before its third block."""
    _load(files)
    _restart(monkeypatch)
    inside, go = threading.Event(), threading.Event()
    calls = [0]

    def chat():
        calls[0] += 1
        if calls[0] == 4:  # one question at the page, then one per block
            inside.set()
            go.wait(10)
        return False

    monkeypatch.setattr(pra, "_chat_needs_the_pc", chat)
    assert pra.page_opened("images")
    assert inside.wait(10)
    return pra._reader, go


def test_a_load_ends_it_at_once_on_linux(studio, monkeypatch):
    reader, go = _held_reader(monkeypatch, studio)
    pra.load_started("images")
    go.set()
    reader.thread.join(10)
    assert reader.read_bytes == 3 * MIB and reader.ended == "a load started"


@pytest.mark.parametrize("same", [True, False])
def test_on_windows_it_goes_on_only_for_a_load_of_the_same_files(
    studio, monkeypatch, same, tmp_path
):
    reader, go = _held_reader(monkeypatch, studio)
    monkeypatch.setattr(pra, "_open_shared", lambda path: open(path, "rb", buffering = 0))
    monkeypatch.setattr(pra.sys, "platform", "win32")
    pra.load_started("images")
    go.set()
    time.sleep(0.2)
    assert reader.thread.is_alive() and reader.read_bytes == 3 * MIB  # it waits for the load's list
    other = tmp_path / "other.safetensors"
    other.write_bytes(b"o")
    pra.note(studio[1:] if same else [str(other)])
    pra.note(studio if same else [str(other), *studio])  # the first list decides
    reader.thread.join(10)
    assert reader.read_bytes == (8 if same else 3) * MIB
    assert reader.ended == ("" if same else "a load started")


def _windows_load(
    monkeypatch,
    files,
    notes,
    account = None,
):
    reader, go = _held_reader(monkeypatch, files)
    monkeypatch.setattr(pra, "_open_shared", lambda path: open(path, "rb", buffering = 0))
    monkeypatch.setattr(pra.sys, "platform", "win32")
    if account is not None:
        monkeypatch.setattr(pra, "_account_here", lambda: account)
    pra.load_started("images")
    for paths in notes:
        pra.note(paths)
    go.set()
    reader.thread.join(10)
    assert not reader.thread.is_alive()
    return reader


def test_a_model_that_shares_only_a_part_ends_it(studio, monkeypatch, tmp_path):
    other = tmp_path / "other_dit.safetensors"
    other.write_bytes(b"o")
    reader = _windows_load(monkeypatch, studio, [studio[1:], [str(other)]])
    assert reader.read_bytes == 3 * MIB and reader.ended == "a load started"


def test_a_load_of_another_account_ends_it_without_a_wait(studio, monkeypatch):
    reader = _windows_load(monkeypatch, studio, [], account = "someone else")
    assert reader.read_bytes == 3 * MIB and reader.ended == "a load started"


def test_a_stopped_load_cannot_add_its_files_to_the_next_one(studio, monkeypatch):
    who = threading.local()
    monkeypatch.setattr(pra, "_account_here", lambda: who.name)
    began, go = threading.Event(), threading.Event()

    def stopped():
        who.name = "a"
        pra.load_started("images")
        began.set()
        go.wait(10)
        pra.note(studio[:1])

    first = threading.Thread(target = stopped)
    first.start()
    assert began.wait(10)
    who.name = "b"
    pra.load_started("images")
    pra.note(studio[1:])
    go.set()
    first.join(10)
    pra.loaded("images")
    assert pra.recorded_files("images", "b") == studio[1:]
    assert pra.recorded_files("images", "a") == []
    pra.forget("b")
    assert pra.recorded_files("images", "b") == []


def test_training_and_a_safetensors_chat_load_count(monkeypatch):
    class Backend:
        loading_models: set = set()
        active = False

        def is_training_active(self):
            return self.active

        is_active = is_training_active

    backend = Backend()
    for module, name in (
        ("core.training.training", "_training_backend"),
        ("core.training.diffusion_training_service", "_service"),
    ):
        fake = types.ModuleType(module)
        setattr(fake, name, backend)
        monkeypatch.setitem(sys.modules, module, fake)
        backend.active = False
        assert pra._busy() == ""
        backend.active = True
        assert pra._busy() == "training needs the PC"
        monkeypatch.setitem(sys.modules, module, None)
    chat = types.ModuleType("core.inference.orchestrator")
    chat.peek_inference_backend = lambda: backend
    monkeypatch.setitem(sys.modules, "core.inference.orchestrator", chat)
    assert pra._busy() == ""
    backend.loading_models = {"m"}
    assert pra._busy() == "chat needs the PC"


def test_a_file_being_read_can_be_deleted_and_written_again(tmp_path):
    path = tmp_path / "w.safetensors"
    path.write_bytes(b"old")
    with pra._open_shared(str(path)) as handle:
        os.unlink(path)
        path.write_bytes(b"new")
        assert handle.read(3) == b"old"
    assert path.read_bytes() == b"new"


def test_a_chat_reply_ends_it(studio, monkeypatch):
    _load(studio)
    _restart(monkeypatch)
    answers = iter([False, False, False, True])
    monkeypatch.setattr(pra, "_chat_needs_the_pc", lambda: next(answers))
    reader = _open()
    assert reader.read_bytes == 2 * MIB and reader.ended == "chat needs the PC"


def test_the_page_reads_after_its_imports_and_never_after_a_load(monkeypatch):
    order = []
    done = threading.Event()
    gate = threading.Event()

    def imports():
        gate.wait(10)
        order.append("imports")

    thread = threading.Thread(target = imports)
    thread.start()
    monkeypatch.setattr(torch_warmup, "_media_page_warm_thread", thread)
    monkeypatch.setattr(torch_warmup, "_media_load_started", False)
    monkeypatch.setattr(torch_warmup, "_media_files_thread", None)
    monkeypatch.setattr(pra, "may_start", lambda: True)
    monkeypatch.setattr(
        pra, "page_opened", lambda kind, logger, account: (order.append(kind), done.set())
    )
    for _ in range(5):  # the page asks again while the first question waits
        torch_warmup.read_last_model_on_page_open("video")
    assert sum(t.name == "media-page-files" for t in threading.enumerate()) == 1
    gate.set()
    assert done.wait(10) and order == ["imports", "video"]
    monkeypatch.setattr(torch_warmup, "_media_load_started", True)
    torch_warmup.read_last_model_on_page_open("video")
    time.sleep(0.1)
    assert order == ["imports", "video"]


def test_a_load_tells_the_reader_before_it_imports_anything(monkeypatch):
    seen = []
    monkeypatch.setattr(pra, "load_started", seen.append)
    monkeypatch.setattr(torch_warmup, "_media_page_warm_thread", None)
    monkeypatch.setattr(torch_warmup, "_media_load_started", False)
    torch_warmup.hand_media_imports_to_load("video load")
    torch_warmup.hand_media_imports_to_load("image load")
    assert seen == ["video", "images"]


def test_opening_the_page_imports_nothing_heavy_for_it():
    code = (
        "import sys; from core.inference import page_read_ahead as p; p.recorded_files('images'); "
        "from core.inference import diffusion_fast_load; "
        "assert not {'torch', 'transformers', 'diffusers'} & set(sys.modules), sorted(sys.modules)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True)
    assert done.returncode == 0, done.stderr


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason = "Linux priorities")
def test_only_the_reader_thread_gets_the_lowest_priority():
    seen = {}

    def run():
        pra._lowest_priority()
        seen["thread"] = os.getpriority(os.PRIO_PROCESS, threading.get_native_id())

    before = os.getpriority(os.PRIO_PROCESS, threading.get_native_id())
    thread = threading.Thread(target = run)
    thread.start()
    thread.join()
    assert seen["thread"] == 19
    assert os.getpriority(os.PRIO_PROCESS, threading.get_native_id()) == before


def _thread_priority(thread):
    if sys.platform != "win32":
        return os.getpriority(os.PRIO_PROCESS, thread)
    import ctypes

    kernel = ctypes.WinDLL("kernel32")
    kernel.OpenThread.restype = ctypes.c_void_p
    kernel.GetThreadPriority.argtypes = kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenThread(0x0040, 0, thread)  # THREAD_QUERY_INFORMATION
    try:
        return kernel.GetThreadPriority(handle)
    finally:
        kernel.CloseHandle(handle)


@pytest.mark.skipif(sys.platform == "darwin", reason = "macOS has no such import")
@pytest.mark.parametrize("undoable", [True, False])
def test_an_import_gets_its_priority_back_from_another_thread(monkeypatch, undoable):
    if sys.platform == "win32":
        if not undoable:
            pytest.skip("Windows can always undo it")
    elif undoable and not pra._nice_can_be_undone():
        pytest.skip("this user cannot raise a priority again")
    elif not undoable:
        monkeypatch.setattr(pra, "_nice_can_be_undone", lambda: False)
    ready, done, seen = threading.Event(), threading.Event(), {}

    def run():
        seen["before"] = _thread_priority(threading.get_native_id())
        seen["undo"] = pra.low_priority_until_needed()
        seen["low"] = _thread_priority(threading.get_native_id())
        ready.set()
        done.wait(30)

    thread = threading.Thread(target = run)
    thread.start()
    try:
        assert ready.wait(30)
        # A thread that could not get out again keeps its processor time.
        lowest = -15 if sys.platform == "win32" else 19
        assert seen["low"] == (lowest if undoable else seen["before"])
        seen["undo"]()
        assert _thread_priority(thread.native_id) == seen["before"]
    finally:
        done.set()
        thread.join()


@pytest.mark.skipif(sys.platform != "linux", reason = "asks Linux")
def test_the_answer_about_undoing_is_what_linux_does():
    can = pra._nice_can_be_undone()
    result = {}

    def run():
        thread = threading.get_native_id()
        was = os.getpriority(os.PRIO_PROCESS, thread)
        os.setpriority(os.PRIO_PROCESS, thread, 19)
        try:
            os.setpriority(os.PRIO_PROCESS, thread, was)
        except OSError:
            pass
        result["back"] = os.getpriority(os.PRIO_PROCESS, thread) == was

    thread = threading.Thread(target = run)
    thread.start()
    thread.join()
    assert result["back"] is can or os.getpriority(os.PRIO_PROCESS, 0) == 19


@pytest.mark.skipif(sys.platform != "win32", reason = "asks the Windows drive")
def test_windows_answers_for_a_real_drive(tmp_path):
    assert pra._windows_drive_is_fast(str(tmp_path)) in (True, False)
    assert pra._windows_drive_is_fast("\\\\server\\share\\x") is False
    pra._lowest_priority()


def test_the_page_knows_that_the_last_models_needed_no_checks(studio, monkeypatch, tmp_path):
    def load(kind, plain):
        pra.load_started(kind)
        pra.note(studio)
        if plain:
            pra.needed_no_checks()
        pra.loaded(kind)

    assert not pra.last_needed_no_checks()
    load("images", True)
    assert pra.last_needed_no_checks()
    load("video", False)
    assert not pra.last_needed_no_checks()
    load("video", True)
    assert pra.last_needed_no_checks()
    load("images", False)
    assert not pra.last_needed_no_checks()
    load("images", True)
    record = next((tmp_path / "cache").glob("images-*.json"))
    record.write_text('{"format": 2, "files": []}', encoding = "utf-8")
    assert not pra.last_needed_no_checks()
    record.write_text("broken", encoding = "utf-8")
    assert not pra.last_needed_no_checks()
