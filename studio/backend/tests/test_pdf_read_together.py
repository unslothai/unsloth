# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A long PDF is shared between several readers and gives what one reader gives."""

from __future__ import annotations

import threading
import time

import pytest

pymupdf = pytest.importorskip("pymupdf")
pytest.importorskip("pymupdf4llm")

from core.rag import parsers, pdf_worker  # noqa: E402
from utils import cpu_threads, host_memory  # noqa: E402

_GB = 1024
# Keeps the interpreter lock for longer than any test, as MuPDF does on a heavy page.
_BUSY = "__import__('re').match('(a+)+$', 'a' * 60 + 'b')"


@pytest.fixture(autouse = True)
def readers(monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_PDF_WORKER", "1")
    monkeypatch.setattr(pdf_worker, "_unavailable_until", 0.0)
    monkeypatch.setattr(parsers, "_ONE_READER_BYTES", 0, raising = False)
    monkeypatch.setattr(pdf_worker, "spare_readers", lambda: 2, raising = False)
    yield
    assert not pdf_worker._unavailable_until
    assert not pdf_worker._files and not pdf_worker._spares
    _close_readers()


def _close_readers():
    while pdf_worker._idle:
        pdf_worker._idle.pop().close()


def _report(
    path,
    pages = 60,
    form = False,
    picture_every = 7,
):
    with pymupdf.open() as doc:
        for number in range(1, pages + 1):
            page = doc.new_page()
            # Heading levels follow all font sizes of the file, so one size waits for the last page.
            page.insert_text(
                (50, 60), f"Chapter {number}", fontsize = 30 if number == pages else 14 + number % 3
            )
            for line in range(12):
                page.insert_text(
                    (50, 100 + 14 * line), f"words {number}.{line} in a row", fontsize = 10
                )
            if number % 5 == 0:
                for y in (300, 330, 360):
                    page.draw_line((50, y), (300, y))
                for x in (50, 150, 300):
                    page.draw_line((x, 300), (x, 360))
                page.insert_text((60, 320), f"cell {number}")
            if number % picture_every == 0:
                pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 20, 20))
                pixmap.clear_with(number)
                box = page.rect if number % 2 else pymupdf.Rect(50, 400, 90, 440)
                page.insert_image(box, pixmap = pixmap)
            if number % 9 == 0:
                page.set_rotation(90)
            if number % 11 == 0:
                page.add_freetext_annot(pymupdf.Rect(50, 500, 300, 540), f"note {number}")
            if form and number % 4 == 0:
                field = pymupdf.Widget()
                field.field_name, field.field_value = f"field{number}", f"value {number}"
                field.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
                field.rect = pymupdf.Rect(50, 600, 200, 620)
                page.add_widget(field)
        doc.save(str(path))
    return str(path)


@pytest.mark.parametrize("form", [False, True])
def test_a_long_pdf_read_by_three_readers_is_the_one_read_by_one(tmp_path, monkeypatch, form):
    path = _report(tmp_path / "a.pdf", form = form)
    data = open(path, "rb").read()

    def everything():
        return [
            parsers._pdf(path, True),
            parsers._pdf(data, False),
            parsers.parse_pdf_bytes(data, first_page = 7, max_pages = 45),
            parsers._read_pdf(path, False, None, 0, frozenset({3, 50})),
        ]

    together = everything()
    assert len(pdf_worker._idle) == 3
    monkeypatch.setattr(pdf_worker, "spare_readers", lambda: 0)
    _close_readers()
    assert everything() == together
    assert len(pdf_worker._idle) == 1
    pages, images, total = together[0]
    assert [page.page_number for page in pages] == list(range(1, 61)) and total == 60
    assert pages[0].text.startswith("##") and pages[-1].text.startswith("# ")
    assert [image.page_number for image in images] == list(range(7, 61, 7))
    assert ("value 8" in pages[7].text) == form
    assert [page.page_number for page in together[2][0]] == list(range(8, 53))


def test_plain_pages_are_the_same_together(tmp_path):
    path = _report(tmp_path / "a.pdf")
    whole = parsers._read_pdf(path, True, None, 0, frozenset({3, 50}))
    assert parsers._read_pdf_together(path, True, None, 0, frozenset({3, 50})) == whole
    assert len(pdf_worker._idle) == 3


@pytest.mark.parametrize("pages, spare", [(19, 2), (60, 0)])
def test_a_short_pdf_or_a_busy_computer_uses_one_reader(tmp_path, monkeypatch, pages, spare):
    monkeypatch.setattr(pdf_worker, "spare_readers", lambda: spare)
    monkeypatch.setattr(pdf_worker, "call_together", None)
    assert len(parsers.parse(_report(tmp_path / "a.pdf", pages = pages))) == pages
    assert len(pdf_worker._idle) == 1


def test_parts_that_fail_are_read_as_one_file(tmp_path, monkeypatch):
    path = _report(tmp_path / "a.pdf", pages = 45)
    whole = parsers._read_pdf(path, True, None, 0, frozenset())
    asked = []
    monkeypatch.setattr(pdf_worker, "call_together", lambda read, jobs: asked.append(jobs))
    assert parsers._pdf(path, True) == whole
    assert [job[-1] for job in asked[0]] == [(0, 3), (1, 3), (2, 3)]


def test_a_part_without_markdown_does_not_count(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_PDF_WORKER", "0")
    path = _report(tmp_path / "a.pdf", pages = 3)
    monkeypatch.setattr(parsers, "_pdf_markdown", lambda *args: None)
    with pytest.raises(ValueError, match = "no Markdown"):
        parsers._read_pdf_part(path, False, None, 0, frozenset(), (0, 2))
    assert len(parsers._read_pdf(path, False, None, 0, frozenset())[0]) == 3


def test_a_long_pdf_with_a_release_that_was_not_checked_is_read_whole(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_PDF_WORKER", "0")
    path = _report(tmp_path / "a.pdf", pages = 5)
    assert parsers._read_pdf(path, False, None, 0, frozenset(), longest = 4) == 5
    monkeypatch.setattr(parsers, "_TABLE_GUARD_PYMUPDF", ())
    assert len(parsers._read_pdf(path, False, None, 0, frozenset(), longest = 4)[0]) == 5


def test_answers_keep_the_order_of_the_jobs():
    slow_first = [("(__import__('time').sleep(1), 1)[1]",), ("2",), ("3",)]
    assert pdf_worker.call_together(eval, slow_first) == [1, 2, 3]


def test_a_job_that_fails_ends_the_others():
    started = time.monotonic()
    assert pdf_worker.call_together(eval, [(_BUSY,), ("1 / 0",), (_BUSY,)]) is None
    # A reader that ended for another reason than its time, such as its memory.
    assert (
        pdf_worker.call_together(eval, [("__import__('os')._exit(1)",), (_BUSY,), (_BUSY,)]) is None
    )
    assert time.monotonic() - started < 60


def test_the_first_page_past_the_time_limit_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(pdf_worker, "_MAX_PAGE_SECONDS", 3)
    path = _report(tmp_path / "a.pdf", pages = 9)

    def heavy(page):
        return (f"(__import__('pymupdf').open({path!r})[{page - 1}], {_BUSY})",)

    with pytest.raises(ValueError, match = "page 4 of this file takes too much time"):
        pdf_worker.call_together(eval, [("1",), heavy(8), heavy(4)])


def test_quitting_ends_all_readers_of_a_file(monkeypatch):
    quitting = threading.Event()
    monkeypatch.setattr(pdf_worker, "_quitting", quitting.is_set)
    jobs = [("__import__('time').sleep(1)",), ("__import__('os')._exit(1)",)]
    take = pdf_worker._take_reader

    def take_and_quit():
        reader = take()
        quitting.set()
        return reader

    monkeypatch.setattr(pdf_worker, "_take_reader", take_and_quit)
    with pytest.raises(pdf_worker.PdfCancelled):
        pdf_worker.call_together(eval, jobs)


def test_a_spare_reader_past_its_memory_leaves_the_file_to_one_reader(monkeypatch):
    pytest.importorskip("psutil")
    monkeypatch.setattr(pdf_worker, "_MAX_SPARE_BYTES", 400 * 1024 * 1024)
    monkeypatch.setattr(pdf_worker, "_MAX_PAGE_SECONDS", 60)
    grow = f"[bytearray(b'x') * (600 * 1024 * 1024), {_BUSY}]"
    started = time.monotonic()
    assert pdf_worker.call_together(eval, [("1",), (grow,)]) is None
    assert time.monotonic() - started < 50
    assert pdf_worker.call_together(eval, [(f"{grow[:-len(_BUSY) - 1]}1][1]",), ("2",)]) == [1, 2]


def test_a_spare_reader_that_cannot_start_leaves_the_file_to_one_reader(monkeypatch):
    take = pdf_worker._take_reader

    def first_only():
        if threading.current_thread() is not threading.main_thread():
            raise OSError("no more processes")
        return take()

    monkeypatch.setattr(pdf_worker, "_take_reader", first_only)
    assert pdf_worker.call_together(eval, [("1",), ("2",)]) is None
    assert not pdf_worker.here()


def test_stop_ends_all_readers_of_a_file(tmp_path):
    path = tmp_path / "a.pdf"
    path.write_bytes(b"x")
    busy = f"(open({str(path)!r}, 'rb'), {_BUSY})"
    stopped = threading.Event()
    timer = threading.Timer(3, stopped.set)
    timer.start()
    started = time.monotonic()
    with pytest.raises(pdf_worker.PdfCancelled), pdf_worker.stop_when(stopped.is_set):
        pdf_worker.call_together(eval, [(busy,)] * 3)
    path.unlink()  # refused on Windows while a process has it open
    assert time.monotonic() - started < 60
    assert not pdf_worker._idle


@pytest.mark.parametrize(
    "cpus, quota, free, files, spares, spare",
    [
        (32, None, 32 * _GB, 0, 0, 3),
        (32, None, 32 * _GB, 1, 0, 1),
        (32, None, 32 * _GB, 1, 1, 1),
        (32, None, 32 * _GB, 1, 3, 0),
        (32, None, 32 * _GB, 2, 0, 0),
        (8, None, 32 * _GB, 0, 0, 3),
        (4, None, 32 * _GB, 0, 0, 1),
        (4, None, 32 * _GB, 1, 0, 0),
        (32, 2, 32 * _GB, 0, 0, 0),
        (2, None, 32 * _GB, 0, 0, 0),
        (8, None, 5 * _GB, 0, 0, 3),
        (8, None, 3 * _GB, 0, 0, 1),
        (8, None, 3 * _GB - 1, 0, 0, 0),
        (8, None, _GB, 0, 0, 0),
        (8, None, None, 0, 0, 0),
        (32, None, 5 * _GB, 1, 0, 1),
        (32, None, 5 * _GB - 1, 1, 0, 0),
    ],
)
def test_readers_to_spare_follow_the_computer(monkeypatch, cpus, quota, free, files, spares, spare):
    monkeypatch.undo()
    monkeypatch.setenv("UNSLOTH_STUDIO_PDF_WORKER", "1")
    monkeypatch.setattr(cpu_threads, "_usable_cpus", lambda: cpus)
    monkeypatch.setattr(cpu_threads, "_cpu_quota_cpus", lambda: quota)
    monkeypatch.setattr(host_memory, "usable_host_ram_mib", lambda: free)
    monkeypatch.setattr(pdf_worker, "_files", files)
    monkeypatch.setattr(pdf_worker, "_spares", spares)
    assert pdf_worker.spare_readers() == spare
    monkeypatch.undo()


def _arrive_together(steps):
    both, places = threading.Barrier(2), []
    threads = [threading.Thread(target = steps, args = (both, places)) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    return sorted(places)


def test_files_that_arrive_together_never_take_the_same_place(monkeypatch):
    def slow_answer():
        taken = pdf_worker._spares
        time.sleep(0.2)
        return 3 - taken

    def steps(both, places):
        both.wait()
        with pdf_worker.spare_places(3) as spare:
            places.append(spare)
            both.wait()

    monkeypatch.setattr(pdf_worker, "spare_readers", slow_answer)
    assert _arrive_together(steps) == [0, 3]


def test_files_that_arrive_together_get_two_readers_each(monkeypatch):
    def steps(both, places):
        with pdf_worker.place_for_file():
            assert pdf_worker.call(eval, ("1",), {}) == 1
            both.wait()  # neither has a reader at this moment
            with pdf_worker.spare_places(3) as spare:
                places.append(spare)
                both.wait()

    monkeypatch.undo()
    monkeypatch.setenv("UNSLOTH_STUDIO_PDF_WORKER", "1")
    monkeypatch.setattr(cpu_threads, "_usable_cpus", lambda: 8)
    monkeypatch.setattr(cpu_threads, "_cpu_quota_cpus", lambda: None)
    monkeypatch.setattr(host_memory, "usable_host_ram_mib", lambda: 32 * _GB)
    assert _arrive_together(steps) == [1, 1]


@pytest.mark.parametrize("end", ["error", "killed", "cancelled"])
def test_places_are_free_again_after_a_reader_ends(monkeypatch, end):
    monkeypatch.setattr(pdf_worker, "_slots", threading.BoundedSemaphore(1))
    second = {"error": "1 / 0", "killed": "__import__('os')._exit(1)", "cancelled": _BUSY}[end]
    started = time.monotonic()

    def stopped():
        return time.monotonic() - started > 3

    for _ in range(2):
        with pdf_worker.spare_places(1) as spare:
            assert spare == 1 and pdf_worker._spares == 1
            if end == "cancelled":
                with pytest.raises(pdf_worker.PdfCancelled), pdf_worker.stop_when(stopped):
                    pdf_worker.call_together(eval, [(_BUSY,), (second,)])
            else:
                assert pdf_worker.call_together(eval, [(_BUSY,), (second,)]) is None
        assert not pdf_worker._files and not pdf_worker._spares
    assert pdf_worker.call(eval, ("1",), {}) == 1


@pytest.mark.parametrize("damage", ["password", "cut", "text"])
def test_a_long_file_that_cannot_be_read_gives_the_same_error(tmp_path, monkeypatch, damage):
    path = _report(tmp_path / "a.pdf", pages = 40)
    if damage == "password":
        with pymupdf.open(path) as doc:
            doc.save(
                path := str(tmp_path / "b.pdf"),
                encryption = pymupdf.PDF_ENCRYPT_AES_256,
                user_pw = "x",
            )
    else:
        data = open(path, "rb").read()
        path = str(tmp_path / "b.pdf")
        with open(path, "wb") as f:
            f.write(data[: len(data) // 2] if damage == "cut" else b"no PDF " * 10_000)

    def outcome():
        try:
            return parsers._pdf(path, True)
        except Exception as exc:  # noqa: BLE001
            return type(exc), str(exc)

    together = outcome()
    monkeypatch.setattr(pdf_worker, "spare_readers", lambda: 0)
    assert outcome() == together
    if damage == "password":
        assert together == (ValueError, "encrypted PDF requires a password")
