# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Multimodal captioning tests: gating, grouping, splice, retrieval."""

from __future__ import annotations

import logging

import pytest

from core.rag import captioner
from core.rag.parsers import Page, ParsedImage

from .test_reasoning_effort_allowlist import MUSE_GLIMMER_TEMPLATE, _gguf_backend


def _img(page):
    return ParsedImage(image_bytes = b"\x89PNG fake", page_number = page, xref = page)


def test_caption_images_runs_when_images_present(monkeypatch):
    monkeypatch.setattr(captioner.config, "CAPTION_IMAGES", False)
    monkeypatch.setattr(captioner, "_caption_one", lambda *a: "a chart")
    out = captioner.caption_images([_img(1)], endpoint = ("http://x", "local"))
    assert out == {1: ["a chart"]}


def test_caption_images_groups_by_page(monkeypatch):
    monkeypatch.setattr(captioner.config, "CAPTION_MAX_IMAGES", 8)
    monkeypatch.setattr(captioner, "_caption_one", lambda base, model, b, t: "a chart of results")
    out = captioner.caption_images([_img(1), _img(1), _img(3)], endpoint = ("http://x", "local"))
    assert out == {1: ["a chart of results", "a chart of results"], 3: ["a chart of results"]}


def test_caption_images_respects_cap(monkeypatch):
    monkeypatch.setattr(captioner.config, "CAPTION_MAX_IMAGES", 2)
    calls = []
    monkeypatch.setattr(captioner, "_caption_one", lambda *a: (calls.append(1) or "cap"))
    captioner.caption_images([_img(i) for i in range(5)], endpoint = ("http://x", "local"))
    assert len(calls) == 2


def test_caption_images_no_endpoint(monkeypatch):
    monkeypatch.setattr(captioner, "vision_endpoint", lambda: None)
    assert captioner.caption_images([_img(1)]) == {}


def test_caption_runaway_guard_applied(monkeypatch):
    # A looping vision model must not flood the index; captions pass _collapse_runaway.
    monkeypatch.setattr(captioner, "_caption_one", lambda *a: "\n".join(["LOOP"] * 40))
    out = captioner.caption_images([_img(1)], endpoint = ("http://x", "local"))
    assert out[1][0].splitlines().count("LOOP") == 3


def test_caption_prompt_and_token_budget(monkeypatch):
    captured: dict = {}

    def fake_vision_complete(base_url, model, image_bytes, *, prompt, timeout, max_tokens):
        captured.update(prompt = prompt, timeout = timeout, max_tokens = max_tokens)
        return "ok"

    monkeypatch.setattr(captioner, "_vision_complete", fake_vision_complete)
    monkeypatch.setattr(captioner.config, "CAPTION_MAX_TOKENS", 277)

    captioner._caption_one("http://x", "local", b"img", 12.0)
    prompt = captured["prompt"].lower()
    assert "transcribe" in prompt
    assert ("axis" in prompt or "axes" in prompt) and "legend" in prompt
    assert "do not invent" in prompt
    assert captured["max_tokens"] == 277
    assert captured["timeout"] == 12.0

    captured.clear()
    monkeypatch.setattr(captioner.config, "OCR_MAX_TOKENS", 999)
    captioner._ocr_one("http://x", "local", b"img", 5.0)
    assert captured["max_tokens"] == 999
    assert "transcribe" in captured["prompt"].lower()


def test_pages_with_figures_and_tiles(tmp_path):
    from core.rag import parsers

    pdf = tmp_path / "fig.pdf"
    _figure_pdf(pdf)
    pgs = parsers.pages_with_figures(str(pdf), max_pages = 4)
    assert pgs == [1]
    tiles = parsers.render_pdf_figure_tiles(str(pdf), pgs, rows = 2, cols = 2, fullpage = True)
    assert len(tiles) == 5  # full page + 2x2 grid
    assert all(t.image_bytes[:8] == b"\x89PNG\r\n\x1a\n" and t.page_number == 1 for t in tiles)
    capped = parsers.render_pdf_figure_tiles(
        str(pdf), pgs, rows = 2, cols = 2, fullpage = True, max_tiles = 3
    )
    assert len(capped) == 3


def test_render_pdf_figure_tiles_zero_grid_no_crash(tmp_path):
    # A misconfigured rows/cols=0 must clamp to 1, not raise ZeroDivisionError.
    import pymupdf

    from core.rag import parsers

    pdf = tmp_path / "blank.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.save(str(pdf))
    doc.close()

    out = parsers.render_pdf_figure_tiles(str(pdf), [1], rows = 0, cols = 0, fullpage = True)
    assert len(out) == 2  # full page + a single 1x1 tile


def test_pages_with_figures_excludes_given_pages(tmp_path):
    import pymupdf

    from core.rag import parsers

    def _draw_chart(page):
        shape = page.new_shape()
        shape.draw_rect(pymupdf.Rect(60, 140, 540, 520))
        for i in range(8):
            shape.draw_line((80, 160 + i * 40), (520, 160 + i * 40))
        shape.finish(color = (0, 0, 0), fill = (0.8, 0.8, 0.9))
        shape.commit()

    pdf = tmp_path / "charts.pdf"
    doc = pymupdf.open()
    _draw_chart(doc.new_page())
    _draw_chart(doc.new_page())
    doc.save(str(pdf))
    doc.close()

    assert parsers.pages_with_figures(str(pdf), max_pages = 4) == [1, 2]
    assert parsers.pages_with_figures(str(pdf), max_pages = 4, exclude_pages = {1}) == [2]
    assert parsers.pages_with_figures(str(pdf), max_pages = 4, exclude_pages = {2}) == [1]


def test_run_skips_figure_work_without_vision_model(
    rag_conn, stub_embeddings, monkeypatch, tmp_path
):
    from core.rag import parsers

    monkeypatch.setattr(captioner.config, "CAPTION_IMAGES", True)
    monkeypatch.setattr(captioner, "vision_endpoint", lambda: None)
    touched: list[str] = []
    monkeypatch.setattr(
        parsers, "pages_with_figures", lambda *a, **k: touched.append("detect") or []
    )
    monkeypatch.setattr(
        parsers, "render_pdf_figure_tiles", lambda *a, **k: touched.append("render") or []
    )

    pdf = tmp_path / "fig.pdf"
    _figure_pdf(pdf)
    _ingest_with_caption(rag_conn, "t1", pdf, None)
    assert touched == []


def test_vision_complete_sends_auth_header(monkeypatch):
    # Direct-stream serves llama-server with --api-key; vision calls must send the bearer.
    import httpx

    monkeypatch.setattr(
        captioner, "_vision_auth_headers", lambda: {"Authorization": "Bearer secret"}
    )
    captured: dict = {}

    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    def fake_post(url, *, json, timeout, headers, trust_env):
        captured.update(url = url, headers = headers, trust_env = trust_env)
        return _Resp()

    monkeypatch.setattr(httpx, "post", fake_post)
    out = captioner._vision_complete(
        "http://x", "local", b"img", prompt = "p", timeout = 5.0, max_tokens = 8
    )
    assert out == "ok"
    assert captured["headers"] == {"Authorization": "Bearer secret"}
    assert captured["trust_env"] is False


def test_vision_complete_omits_header_when_unauthenticated(monkeypatch):
    import httpx

    monkeypatch.setattr(captioner, "_vision_auth_headers", lambda: None)
    captured: dict = {}

    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    def fake_post(url, *, json, timeout, headers, trust_env):
        captured["headers"] = headers
        captured["trust_env"] = trust_env
        return _Resp()

    monkeypatch.setattr(httpx, "post", fake_post)
    captioner._vision_complete("http://x", "local", b"i", prompt = "p", timeout = 5.0, max_tokens = 8)
    assert captured["headers"] is None
    assert captured["trust_env"] is False


def test_vision_complete_carries_a_budget_changed_since_launch(monkeypatch):
    from types import SimpleNamespace

    import httpx

    import routes.inference as inference_route

    backend = SimpleNamespace(
        _launched_reasoning_budget = (-1, ""),
        _reasoning_budget = 90,
        _reasoning_budget_message = "Answer now.",
    )
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: backend)
    sent: dict = {}
    monkeypatch.setattr(
        httpx, "post", lambda _url, *, json, **_kwargs: sent.update(json) or SimpleNamespace()
    )
    captioner._vision_complete("http://x", "local", b"i", prompt = "p", timeout = 5.0, max_tokens = 8)
    assert (sent["thinking_budget_tokens"], sent["reasoning_budget_message"]) == (90, "Answer now.")


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        (MUSE_GLIMMER_TEMPLATE, {"enable_thinking": False, "reasoning_effort": "low"}),
        ("{%- if enable_thinking %}<think>{%- endif %}", {"enable_thinking": False}),
        ("{{ messages }}", {"enable_thinking": False}),
    ],
)
def test_image_description_leaves_room_for_a_model_that_always_reasons(
    monkeypatch, template, expected
):
    import httpx

    import routes.inference as inference_route

    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: _gguf_backend(template))
    sent: dict = {}

    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"choices": [{"message": {"content": "A red sign."}}]}

    monkeypatch.setattr(httpx, "post", lambda url, *, json, **_kw: sent.update(json) or _Resp())

    assert captioner.describe_image(b"img", ("http://x", "local")) == "A red sign."
    assert sent["chat_template_kwargs"] == expected
    assert sent["max_tokens"] == captioner.config.CAPTION_MAX_TOKENS


def test_merge_page_captions_dedups():
    out = captioner.merge_page_captions({1: ["MatMul\nScale", "Scale\nSoftMax"]})
    text = out[1][0]
    assert text.lower().count("scale") == 1
    assert "MatMul" in text and "SoftMax" in text


def test_splice_captions_appends_to_right_page():
    pages = [Page("body one", 1, 8), Page("body two", 2, 8)]
    out = captioner.splice_captions(pages, {2: ["a diagram of X"]})
    assert out[0].text == "body one"
    assert "a diagram of X" in out[1].text
    assert out[1].text.startswith("body two")
    assert out[1].char_count == len(out[1].text)


def test_splice_captions_noop_when_empty():
    pages = [Page("body", 1, 4)]
    assert captioner.splice_captions(pages, {}) is pages


def test_captioned_text_is_searchable(rag_home, stub_embeddings, monkeypatch):
    from core.rag import retrieval, store
    from storage import rag_db

    pages = [Page("Section 1 intro text about models.", 1, 33)]
    pages = captioner.splice_captions(
        pages, {1: ["bar chart comparing throughput across quantizations"]}
    )
    from core.rag import chunking, embeddings

    chunks = chunking.chunk_pages(
        pages, max_tokens = 128, overlap = 16, count = embeddings.token_counter(None)
    )
    vecs = embeddings.encode([c.text for c in chunks], normalize = True)

    conn = rag_db.get_connection()
    try:
        kb_id = store.create_kb(conn, name = "kb")
        scope = store.kb_scope(kb_id)
        doc_id = store.create_document(conn, scope = scope, filename = "d.pdf", sha256 = "h")
        store.add_chunks(conn, scope, doc_id, chunks, vecs)
        hits = retrieval.retrieve_lexical(conn, scope, "throughput quantizations", k = 5)
    finally:
        conn.close()
    assert hits, "spliced caption text should be retrievable via lexical search"


def _figure_pdf(path):
    """A born-digital PDF: real text (not scanned) plus a vector drawing detected as a figure."""
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(
        pymupdf.Rect(40, 40, 550, 120),
        "Quarterly revenue report. The chart below shows the trend.",
        fontsize = 11,
    )
    shape = page.new_shape()
    shape.draw_rect(pymupdf.Rect(60, 140, 540, 520))
    for i in range(8):
        shape.draw_line((80, 160 + i * 40), (520, 160 + i * 40))
    shape.finish(color = (0, 0, 0), fill = (0.8, 0.8, 0.9))
    shape.commit()
    doc.save(str(path))
    doc.close()


def _ingest_with_caption(rag_conn, thread_id, path, caption):
    from core.rag import ingestion, store

    scope = store.thread_scope(thread_id)
    document_id = store.create_document(
        rag_conn,
        scope = scope,
        filename = "fig.pdf",
        sha256 = str(path) + str(caption),
        thread_id = thread_id,
        status = "pending",
        stored_path = str(path),
    )
    job_id = ingestion._new_job(rag_conn, document_id, scope)
    # _run(job_id, document_id, scope, stored_path, model_name, ocr, caption)
    ingestion._run(job_id, document_id, scope, str(path), None, None, caption)
    return store.get_document(rag_conn, document_id)


@pytest.mark.parametrize("vision", [True, False])
def test_indexing_holds_the_vision_model_until_the_text_is_final(
    rag_conn, stub_embeddings, monkeypatch, tmp_path, vision
):
    from core.inference import llama_keepwarm as keepwarm
    from core.rag import chunking, ingestion, parsers

    loaded = ("http://x", "local") if vision else None
    monkeypatch.setattr(captioner, "_loaded_vision_model", lambda: loaded)
    held = {}

    def spy(module, name):
        real = getattr(module, name)

        def call(*args, **kwargs):
            held[name] = keepwarm._background_use
            return real(*args, **kwargs)

        monkeypatch.setattr(module, name, call)

    spy(parsers, "parse")
    spy(chunking, "chunk_pages")
    spy(ingestion, "_embed_all")
    path = tmp_path / "fig.pdf"
    _figure_pdf(path)
    _ingest_with_caption(rag_conn, "t-hold", path, False)
    assert held == {"parse": int(vision), "chunk_pages": int(vision), "_embed_all": 0}
    assert keepwarm._background_use == 0


def test_caption_override_true_runs_when_config_off(
    rag_conn, stub_embeddings, monkeypatch, tmp_path
):
    from core.rag import tool

    monkeypatch.setattr(captioner.config, "CAPTION_IMAGES", False)
    monkeypatch.setattr(captioner, "vision_endpoint", lambda: ("http://x", "local"))
    monkeypatch.setattr(captioner, "_caption_one", lambda *a: "bar chart of revenue wombat-7")

    pdf = tmp_path / "fig.pdf"
    _figure_pdf(pdf)
    _ingest_with_caption(rag_conn, "t1", pdf, True)

    text, _ = tool.whole_document_context(scope_thread_id = "t1", max_tokens = 6000)
    assert "wombat-7" in text


def test_caption_override_false_skips_when_config_on(
    rag_conn, stub_embeddings, monkeypatch, tmp_path
):
    monkeypatch.setattr(captioner.config, "CAPTION_IMAGES", True)
    monkeypatch.setattr(captioner, "vision_endpoint", lambda: ("http://x", "local"))
    called = []
    monkeypatch.setattr(captioner, "_caption_one", lambda *a: called.append(1) or "should not run")

    pdf = tmp_path / "fig.pdf"
    _figure_pdf(pdf)
    _ingest_with_caption(rag_conn, "t1", pdf, False)

    assert called == []


def test_caption_none_follows_config(rag_conn, stub_embeddings, monkeypatch, tmp_path):
    monkeypatch.setattr(captioner, "vision_endpoint", lambda: ("http://x", "local"))
    seen = []
    monkeypatch.setattr(captioner, "_caption_one", lambda *a: seen.append(1) or "chart caption")

    monkeypatch.setattr(captioner.config, "CAPTION_IMAGES", False)
    pdf_off = tmp_path / "off.pdf"
    _figure_pdf(pdf_off)
    _ingest_with_caption(rag_conn, "t1", pdf_off, None)
    assert seen == []

    monkeypatch.setattr(captioner.config, "CAPTION_IMAGES", True)
    pdf_on = tmp_path / "on.pdf"
    _figure_pdf(pdf_on)
    _ingest_with_caption(rag_conn, "t2", pdf_on, None)
    assert seen


def _describe(caplog, png, endpoint):
    """describe_image, failing with the error it logs: a caption that raised reads as None to ingestion."""
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger = captioner.logger.name):
        text = captioner.describe_image(png, endpoint)
    raised = [
        repr(r.exc_info[1])
        for r in caplog.records
        if r.name == captioner.logger.name and r.exc_info
    ]
    assert not raised, raised
    return text


def test_a_loaded_mlx_vision_model_captions_in_process(monkeypatch, caplog):
    import contextvars
    import io
    from types import SimpleNamespace
    from PIL import Image
    from routes import inference

    calls, caller = [], contextvars.ContextVar("caller", default = None)

    def generate(**kwargs):
        calls.append({**kwargs, "caller": caller.get()})
        yield from ("TEXT:", "TEXT: Revenue  ")

    backend = SimpleNamespace(active_model_name = "mlx-vlm", models = {"mlx-vlm": {"is_vision": True}})
    backend._serves_mlx, backend.generate_chat_response = lambda: True, generate
    idle = SimpleNamespace(is_loaded = False)
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: idle)
    monkeypatch.setattr(inference, "_peek_inference_backend", lambda: backend)
    Image.new("RGB", (4, 4)).save(png := io.BytesIO(), format = "PNG")

    endpoint, _ = captioner.vision_endpoint(), caller.set("account")
    assert _describe(caplog, png.getvalue(), endpoint) == "TEXT: Revenue"
    assert captioner.vision_slots() == 1
    gguf = SimpleNamespace(
        is_loaded = True, is_vision = True, base_url = "http://x", effective_parallel_slots = 4
    )
    with monkeypatch.context() as loaded:
        loaded.setattr(inference, "get_llama_cpp_backend", lambda: gguf)
        assert captioner.vision_slots() == 4
    [call] = calls
    assert call["messages"] == [{"role": "user", "content": captioner._DESCRIBE_PROMPT}]
    assert (call["image"].size, call["temperature"], call["caller"]) == ((4, 4), 0.0, "account")
    assert call.get("enable_thinking") is None and endpoint == (captioner._IN_PROCESS, "mlx-vlm")
    inkling = "<|content_thinking|><|end_message|>{{ reasoning_effort }}"
    for template, effort in (
        ("{{ enable_thinking }}", None),
        ("{{ reasoning_effort }}", "low"),
        (MUSE_GLIMMER_TEMPLATE, "low"),
        ({"default": MUSE_GLIMMER_TEMPLATE}, "low"),
        ("{%- if reasoning_effort not in ['none', 'high'] %}{{ raise_exception('x') }}", "none"),
        (inkling, None),
    ):
        backend.models["mlx-vlm"]["chat_template_info"] = {"template": template}
        assert _describe(caplog, png.getvalue(), endpoint) == "TEXT: Revenue"
        assert calls[-1]["enable_thinking"] is False
        assert calls[-1]["reasoning_effort"] == effort
    backend.models["mlx-vlm"]["is_vision"] = False
    assert captioner.vision_endpoint() is None
    switch = lambda **_kw: iter([setattr(backend, "active_model_name", "b") or "TEXT: b"])  # noqa: E731
    backend.generate_chat_response = switch
    assert _describe(caplog, png.getvalue(), endpoint) is None


def test_mlx_ocr_indexes_only_the_answer(monkeypatch):
    import io
    from types import SimpleNamespace
    from PIL import Image
    from routes import inference

    flags = {"supports_reasoning": True, "reasoning_always_on": True}
    info = {"is_vision": True, "chat_template_info": {"renderer_reasoning": flags}}
    replies = iter(["<think>reading</think> Total", "<think>unfinished"])
    backend = SimpleNamespace(
        active_model_name = "vlm",
        models = {"vlm": info},
        _serves_mlx = lambda: True,
        generate_chat_response = lambda **kwargs: iter([next(replies)]),
    )
    monkeypatch.setattr(inference, "_peek_inference_backend", lambda: backend)
    Image.new("RGB", (4, 4)).save(png := io.BytesIO(), format = "PNG")
    pages = {1: png.getvalue(), 2: png.getvalue()}
    assert captioner.ocr_pages(pages, endpoint = (captioner._IN_PROCESS, "vlm")) == {1: "Total"}


def test_vision_complete_records_the_loaded_model_once(monkeypatch):
    from types import SimpleNamespace

    import httpx
    import routes.inference as inference_route
    from storage import api_usage_db

    backend = SimpleNamespace(model_identifier = "sample/vision")
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: backend)
    entries = []
    monkeypatch.setattr(api_usage_db, "enqueue_api_usage", entries.append)

    def complete(url, **kwargs):
        backend.model_identifier = "sample/next"
        return httpx.Response(
            200,
            request = httpx.Request("POST", url),
            json = {
                "choices": [{"message": {"content": "page"}}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 40},
            },
        )

    monkeypatch.setattr(httpx, "post", complete)
    assert (
        captioner._vision_complete("http://x", "local", b"i", prompt = "p", timeout = 5, max_tokens = 80)
        == "page"
    )
    assert [(e.model, e.endpoint, e.total_tokens) for e in entries] == [
        ("sample/vision", "/v1/chat/completions", 940)
    ]
