# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import os
import signal
import sys
import threading
import time
from types import SimpleNamespace

import pytest

pymupdf = pytest.importorskip("pymupdf")

from core.rag import locators, parsers, pdf_ocr, pdf_worker  # noqa: E402
from utils import process_lifetime  # noqa: E402


@pytest.fixture(autouse = True)
def readers(monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_PDF_WORKER", "1")
    monkeypatch.setattr(pdf_worker, "_unavailable_until", 0.0)
    yield
    assert not pdf_worker._unavailable_until
    while pdf_worker._idle:
        pdf_worker._idle.pop().close()


def _pdf(
    path,
    *contents,
    password = None,
):
    with pymupdf.open() as doc:
        for number, content in enumerate(contents, 1):
            page = doc.new_page()
            page.insert_text((72, 72), f"Report page {number}")
            doc.update_stream(
                page.get_contents()[0],
                page.read_contents() + content,
                compress = True,
            )
        locked = (
            {"encryption": pymupdf.PDF_ENCRYPT_AES_256, "user_pw": password} if password else {}
        )
        doc.save(str(path), **locked)
    return str(path)


# Keeps the interpreter lock for longer than any test, as MuPDF does on a heavy page.
_BUSY = "__import__('re').match('(a+)+$', 'a' * 60 + 'b')"


def _busy_on_page_two(path):
    return f"(lambda doc: (doc[0], doc[1], {_BUSY}))(__import__('pymupdf').open({path!r}))"


def _texts(pages):
    return [page.text.strip() for page in pages]


def test_results_are_those_of_this_process(tmp_path, monkeypatch):
    grid = b" ".join(
        b"72 %d m 400 %d l S %d 100 m %d 400 l S" % (y, y, y, y) for y in (100, 200, 300, 400)
    )
    path = _pdf(tmp_path / "a.pdf", grid, b"100 100 300 300 re f", b"")
    book = tmp_path / "a.fb2"
    book.write_text(
        '<FictionBook xmlns="http://www.gribuser.ru/xml/fictionbook/2.0"><body><section>'
        "<p>First words.</p><p>Last words.</p></section></body></FictionBook>"
    )

    def everything():
        pages, images = parsers.parse(path, want_images = True)
        with open(path, "rb") as f:
            part = parsers.parse_pdf_bytes(f.read(), first_page = 1, max_pages = 1)
        chunk = SimpleNamespace(source_page_index = 0, page_char_start = 0, page_char_end = 6)
        return (
            pages,
            images,
            part,
            parsers.pages_with_figures(path),
            parsers.render_pdf_pages(path, [1, 3], dpi = 40),
            parsers.render_pdf_figure_tiles(path, [2], dpi = 40),
            locators.pdf_regions_for_chunks(path, pages, [chunk]),
            parsers.mupdf_document_text(str(book)),
        )

    apart = everything()
    assert len(pdf_worker._idle) == 1
    monkeypatch.setenv("UNSLOTH_STUDIO_PDF_WORKER", "0")
    assert apart == everything()
    assert len(apart[0]) == 3 and apart[2][1] == 3
    assert apart[-1] == "First words.\n\nLast words."


def test_a_page_past_the_time_limit_ends_with_a_clear_error(tmp_path):
    path = _pdf(tmp_path / "a.pdf", b"", b"", b"")
    longest, last, done = 0.0, time.perf_counter(), threading.Event()

    def beat():
        nonlocal longest, last
        while not done.wait(0.01):
            now = time.perf_counter()
            longest, last = max(longest, now - last), now

    watcher = threading.Thread(target = beat)
    watcher.start()
    started = time.perf_counter()
    try:
        with pytest.raises(ValueError, match = "page 2 of this file takes too much time or memory"):
            pdf_worker.call(eval, (_busy_on_page_two(path),), {}, 3)
    finally:
        done.set()
        watcher.join()
    assert time.perf_counter() - started < 60
    assert longest < 2, "this process stood still"
    assert _texts(parsers.parse(path)) == [f"Report page {number}" for number in (1, 2, 3)]


def test_a_document_past_its_time_limit_names_no_page(tmp_path):
    path = _pdf(tmp_path / "a.pdf", b"", b"", b"")
    slow = (
        "(lambda time, doc: (doc[0], setattr(time, 'monotonic', lambda: float('inf')), doc[1]))"
        f"(__import__('time'), __import__('pymupdf').open({path!r}))"
    )
    with pytest.raises(pdf_worker.PdfStopped, match = "^this file takes too much") as stopped:
        pdf_worker.call(eval, (slow,), {}, 60)
    assert stopped.value.page is None


def test_figures_and_pictures_leave_out_a_page_past_the_limit(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_PDF_WORKER", "0")
    path = _pdf(tmp_path / "a.pdf", b"100 100 300 300 re f", b"100 100 300 300 re f")
    pages, tiles, figures = (
        parsers._render_pages,
        parsers._render_figure_tiles,
        parsers._find_figure_pages,
    )

    def stops(read, includes_page_one):
        def stopping(*args):
            if includes_page_one(args):
                raise pdf_worker.PdfStopped(1)
            return read(*args)

        return stopping

    monkeypatch.setattr(parsers, "_render_pages", stops(pages, lambda args: 1 in args[1]))
    monkeypatch.setattr(parsers, "_render_figure_tiles", stops(tiles, lambda args: 1 in args[1]))
    monkeypatch.setattr(
        parsers, "_find_figure_pages", stops(figures, lambda args: 1 not in args[4])
    )
    assert list(parsers.render_pdf_pages(path, [1, 2], dpi = 20)) == [2]
    found = parsers.render_pdf_figure_tiles(path, [1, 2], dpi = 20)
    assert {tile.page_number for tile in found} == {2}
    assert parsers.pages_with_figures(path) == [2]


def test_every_page_past_the_limit_ends_the_search(tmp_path, monkeypatch):
    calls = []

    def stopping(path, wanted, dpi):
        calls.append(wanted)
        raise pdf_worker.PdfStopped(min(wanted))

    monkeypatch.setattr(parsers, "_render_pages", stopping)
    assert parsers.render_pdf_pages("a.pdf", range(1, 9)) == {}
    assert len(calls) == 4


@pytest.mark.parametrize(
    "heavy, reads, ends",
    [({2}, 2, "read"), ({1, 2, 3, 4}, 5, "read"), ({0}, 2, "read"), ({-3}, 2, "error")],
)
def test_a_page_with_slow_tables_is_read_as_plain_text(monkeypatch, heavy, reads, ends):
    seen = []

    def read(source, want_images, max_pages, first_page, plain):
        seen.append(plain)
        for page in heavy:
            # 0: no page known; -3: page 3 is too heavy even for its plain text.
            if page < 0 or (plain is not None and page not in plain):
                raise pdf_worker.PdfStopped(abs(page) or None)
        return ["read"]

    monkeypatch.setattr(parsers, "_read_pdf", read)
    if ends == "read":
        assert parsers._pdf("a.pdf", False) == ["read"]
    else:
        with pytest.raises(ValueError, match = "page 3 of this file"):
            parsers._pdf("a.pdf", False)
    assert len(seen) == reads
    assert reads < 5 or seen[-1] is None


def test_plain_pages_leave_the_others_as_they_are(tmp_path):
    path = _pdf(tmp_path / "a.pdf", b"", b"", b"")
    whole = parsers._read_pdf(path, False, None, 0, frozenset())[0]
    mixed = parsers._read_pdf(path, False, None, 0, frozenset({2}))[0]
    assert [mixed[0], mixed[2]] == [whole[0], whole[2]]
    assert mixed[1].text.strip() == "Report page 2"


def test_a_map_is_read_without_listing_its_drawings(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_PDF_WORKER", "0")
    content = b" ".join(
        b"%d %d m %d %d l S" % (x, y, x + 2, y + 2)
        for y in range(100, 620, 2)
        for x in range(0, 600, 2)
    )
    path = _pdf(tmp_path / "map.pdf", content + b" " + content)
    listed = []
    for name in ("get_drawings", "get_cdrawings", "cluster_drawings"):
        monkeypatch.setattr(
            pymupdf.Page, name, lambda *a, _name = name, **k: listed.append(_name) or []
        )
    assert _texts(parsers.parse(path)) == ["Report page 1"]
    assert parsers.pages_with_figures(path) == [1]
    assert not listed


def test_a_page_with_very_many_drawings_keeps_its_text(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_PDF_WORKER", "0")
    path = _pdf(tmp_path / "map.pdf", b"", b"0 0 50 50 re f " * 60, b"")
    monkeypatch.setattr(parsers, "_MAX_PAGE_DRAWINGS", 50)
    assert [text.strip("# *") for text in _texts(parsers.parse(path))] == [
        f"Report page {number}" for number in (1, 2, 3)
    ]
    assert parsers.pages_with_figures(path) == [2]


def test_a_reader_past_the_memory_limit_is_ended(tmp_path, monkeypatch):
    pytest.importorskip("psutil")
    monkeypatch.setattr(pdf_worker, "_MAX_BYTES", 400 * 1024 * 1024)
    grow = (
        "[bytearray(b'x') * (300 * 1024 * 1024), bytearray(b'x') * (300 * 1024 * 1024), "
        + _BUSY
        + "]"
    )
    started = time.perf_counter()
    with pytest.raises(ValueError, match = "too much time or memory"):
        pdf_worker.call(eval, (grow,), {}, 100)
    assert time.perf_counter() - started < 60
    assert _texts(parsers.parse(_pdf(tmp_path / "a.pdf", b""))) == ["Report page 1"]


def test_a_reader_left_large_is_not_used_again(monkeypatch):
    pytest.importorskip("psutil")
    assert pdf_worker.call(eval, ("1",), {}) == 1
    assert len(pdf_worker._idle) == 1
    monkeypatch.setattr(pdf_worker, "_MAX_BYTES", 600 * 1024 * 1024)
    keep = "__import__('builtins').__dict__.setdefault('kept', bytearray(b'x') * (300 * 1024 * 1024))[0]"
    assert pdf_worker.call(eval, (keep,), {}) == ord("x")
    assert not pdf_worker._idle


def test_stop_ends_a_read_that_is_running():
    stopped = threading.Event()
    timer = threading.Timer(3, stopped.set)
    timer.start()
    started = time.perf_counter()
    with pytest.raises(pdf_worker.PdfCancelled), pdf_worker.stop_when(stopped.is_set):
        pdf_worker.call(eval, (_BUSY,), {}, 100)
    assert time.perf_counter() - started < 60


def test_other_pdfs_are_read_beside_a_slow_one(tmp_path):
    ended = []

    def read_slow():
        try:
            pdf_worker.call(eval, (_BUSY,), {}, 15)
        except ValueError as exc:
            ended.append(exc)

    thread = threading.Thread(target = read_slow)
    thread.start()
    for number in range(3):
        assert parsers.parse(_pdf(tmp_path / f"{number}.pdf", b""))
    assert not ended and thread.is_alive()
    thread.join(90)
    assert len(ended) == 1


def test_errors_of_the_parser_arrive_unchanged(tmp_path):
    with pytest.raises(ValueError, match = "requires a password"):
        parsers.parse(_pdf(tmp_path / "locked.pdf", b"", password = "x"))
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a PDF")
    with pytest.raises(Exception, match = "(?i)open|no objects|broken"):
        parsers.parse(str(broken))


def test_a_reader_that_cannot_start_does_not_stop_pdfs(tmp_path, monkeypatch):
    path = _pdf(tmp_path / "a.pdf", b"")
    monkeypatch.setattr(pdf_worker.sys, "executable", str(tmp_path / "missing"))
    assert _texts(parsers.parse(path)) == ["Report page 1"]
    assert pdf_worker.here()
    monkeypatch.undo()
    monkeypatch.setenv("UNSLOTH_STUDIO_PDF_WORKER", "1")
    pdf_worker._unavailable_until = time.monotonic() - 1
    assert _texts(parsers.parse(path)) == ["Report page 1"]
    assert len(pdf_worker._idle) == 1
    pdf_worker._unavailable_until = 0.0


def test_a_reader_leaves_with_its_parent_pipe(tmp_path):
    parsers.parse(_pdf(tmp_path / "a.pdf", b""))
    reader = pdf_worker._idle.pop()
    assert reader.process.poll() is None
    reader.process.stdin.close()
    assert reader.process.wait(20) == 0
    reader.process.stdout.close()


def _until(true, seconds = 30):
    end = time.monotonic() + seconds
    while not true() and time.monotonic() < end:
        time.sleep(0.05)
    assert true()


def _tracked():
    return set(process_lifetime._tracked_pids)


def test_quitting_ends_a_read_that_is_running(monkeypatch):
    monkeypatch.setattr(process_lifetime, "_shutdown_latch", threading.Event())
    before, ended = _tracked(), []

    def read():
        try:
            pdf_worker.call(eval, (_BUSY,), {}, 100)
        except ValueError as exc:
            ended.append(exc)

    thread = threading.Thread(target = read)
    thread.start()
    _until(lambda: _tracked() - before)
    time.sleep(2)
    started = time.monotonic()
    process_lifetime.mark_process_shutting_down()
    for pid in _tracked() - before:
        process_lifetime.terminate_pid(pid)
    thread.join(30)
    assert time.monotonic() - started < 20
    assert isinstance(ended[0], pdf_worker.PdfCancelled)
    with pytest.raises(pdf_worker.PdfCancelled):
        pdf_worker.call(eval, ("1",), {})
    _until(lambda: _tracked() == before)


def test_a_reader_that_left_is_not_tracked(tmp_path):
    before = _tracked()
    parsers.parse(_pdf(tmp_path / "a.pdf", b""))
    assert len(_tracked() - before) == 1
    pdf_worker._idle[0].process.kill()
    _until(lambda: _tracked() == before)


@pytest.mark.skipif(sys.platform == "win32", reason = "a reader has no console there")
def test_ctrl_c_in_the_terminal_leaves_readers_to_studio(tmp_path):
    path = _pdf(tmp_path / "a.pdf", b"")
    parsers.parse(path)
    reader = pdf_worker._idle[0]
    os.kill(reader.pid, signal.SIGINT)
    time.sleep(0.5)
    parsers.parse(path)
    assert pdf_worker._idle == [reader]


def test_a_cancelled_upload_ends_its_reader_before_the_file_is_removed(tmp_path):
    from routes.data_recipe import seed

    path = _pdf(tmp_path / "a.pdf", b"")
    before = _tracked()

    async def cancel():
        reading = asyncio.create_task(
            seed._with_pdf_reader(
                pdf_worker.call, eval, (f"(open({path!r}, 'rb'), {_BUSY})",), {}, 100
            )
        )
        while not _tracked() - before:
            await asyncio.sleep(0.05)
        await asyncio.sleep(2)
        started = time.monotonic()
        reading.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reading
        os.unlink(path)  # refused on Windows while a process has it open
        assert time.monotonic() - started < 20

    asyncio.run(cancel())
    _until(lambda: _tracked() == before)


def test_many_pages_are_rendered_in_parts(tmp_path, monkeypatch):
    path = _pdf(tmp_path / "a.pdf", *[b""] * 5)
    monkeypatch.setenv("UNSLOTH_STUDIO_PDF_WORKER", "0")
    whole = parsers.render_pdf_pages(path, range(1, 6), dpi = 20)
    parts, render = [], parsers._render_pages

    def rendered(path, wanted, dpi):
        parts.append(wanted)
        return render(path, wanted, dpi)

    monkeypatch.setattr(parsers, "_RENDER_BATCH", 2)
    monkeypatch.setattr(parsers, "_render_pages", rendered)
    assert parsers.render_pdf_pages(path, [5, 4, 3, 2, 1, 1], dpi = 20) == whole
    assert list(whole) == [1, 2, 3, 4, 5]
    assert parts == [{1, 2}, {3, 4}, {5}]


def test_ocr_ends_after_three_pages_past_the_limit(monkeypatch):
    asked = []

    def ocr(path, number):
        asked.append(number)
        if number != 2:
            raise pdf_worker.PdfStopped(number)
        return "read"

    monkeypatch.setattr(pdf_ocr, "_ocr_page", ocr)
    assert pdf_ocr.ocr_pages("a.pdf", range(1, 9)) == {2: "read"}
    assert asked == [1, 2, 3, 4]


def test_ocr_of_a_page_runs_in_a_reader(tmp_path):
    path = _pdf(tmp_path / "a.pdf", b"")
    pdf_ocr.ocr_pages(path, [1])
    assert len(pdf_worker._idle) == 1
    assert pdf_worker._idle[0].pid != os.getpid()
