# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import io
import os
import time
from pathlib import Path

import numpy as np
import pytest

from core.rag import config, embeddings, ingestion, media, reembed, store
from core.rag.embed_llama_server import LlamaServerBackend
from storage import rag_db

if os.environ.get("CI"):
    # The video tests importorskip av; under CI a missing wheel must fail, not skip.
    import av  # noqa: F401


def _png(
    path,
    size = (1600, 1200),
    color = "red",
):
    from PIL import Image
    Image.new("RGB", size, color).save(path)
    return str(path)


def _mp4(
    path,
    seconds = 3,
    fps = 10,
):
    av = pytest.importorskip("av")
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate = fps)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(seconds * fps):
            frame = av.VideoFrame.from_ndarray(
                np.full((48, 64, 3), (i * 7) % 255, dtype = np.uint8), format = "rgb24"
            )
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    return str(path)


@pytest.fixture
def stub_media(stub_embeddings, monkeypatch):
    calls = []

    def fake(images, *, model_name = None):
        calls.append(len(images))
        rows = [
            np.roll(np.eye(stub_embeddings, dtype = np.float32)[0], i) for i in range(len(images))
        ]
        return rows, "llama-server:stub"

    monkeypatch.setattr(embeddings, "encode_media_with_identity", fake)
    monkeypatch.setattr(embeddings, "media_embedding_possible", lambda model_name = None: True)
    return calls


def _wait(job_id, timeout = 30.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = ingestion.get_job_status(job_id)
        if status and status["status"] in ("completed", "failed"):
            return status
        time.sleep(0.05)
    raise AssertionError("ingestion did not finish")


def test_frame_times_cap_and_spacing(monkeypatch):
    monkeypatch.setattr(config, "VIDEO_FRAME_INTERVAL_S", 5.0)
    monkeypatch.setattr(config, "VIDEO_MAX_FRAMES", 4)
    assert media.frame_times(2.0) == [0.0]
    assert media.frame_times(12.0) == [0.0, 5.0, 10.0]
    assert media.frame_times(400.0) == [0.0, 100.0, 200.0, 300.0]
    assert media.frame_times(0.0) == [0.0]


def test_image_items_downscale_to_jpeg(tmp_path, monkeypatch):
    from PIL import Image

    monkeypatch.setattr(config, "MEDIA_MAX_EDGE", 512)
    items = media.items(_png(tmp_path / "a.png"), "a.png")
    assert [i.text for i in items] == ["[Image] a.png"]
    assert items[0].kind == "image"
    with Image.open(io.BytesIO(items[0].jpeg)) as image:
        assert image.format == "JPEG" and max(image.size) == 512


def test_video_items_one_per_sampled_frame(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "VIDEO_FRAME_INTERVAL_S", 1.0)
    items = media.items(_mp4(tmp_path / "clip.mp4", seconds = 3), "clip.mp4")
    assert [i.text for i in items] == [
        "[Video] clip.mp4 at 0:00.000",
        "[Video] clip.mp4 at 0:01.000",
        "[Video] clip.mp4 at 0:02.000",
    ]
    assert {i.kind for i in items} == {"video"}
    again = media.items(str(tmp_path / "clip.mp4"), "clip.mp4")
    assert [i.jpeg for i in again] == [i.jpeg for i in items]


# 31 frames end at 3.1 s: the last frame's own length puts 0:03 inside the clip.
@pytest.mark.parametrize("frames, stamps", [(30, 3), (31, 4)])
def test_streamed_video_without_duration_is_sampled_past_the_first_frame(
    tmp_path, monkeypatch, frames, stamps
):
    av = pytest.importorskip("av")
    monkeypatch.setattr(config, "VIDEO_FRAME_INTERVAL_S", 1.0)

    class _Pipe:
        def __init__(self):
            self.buf = io.BytesIO()

        def write(self, data):
            return self.buf.write(data)

    pipe = _Pipe()
    with av.open(pipe, "w", format = "matroska") as out:
        stream = out.add_stream("mpeg4", rate = 10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(frames):
            frame = av.VideoFrame.from_ndarray(
                np.full((48, 64, 3), i * 8, dtype = np.uint8), format = "rgb24"
            )
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    path = tmp_path / "live.mkv"
    path.write_bytes(pipe.buf.getvalue())
    with av.open(str(path)) as container:
        assert container.duration is None
    assert [i.text for i in media.items(str(path), "live.mkv")] == [
        f"[Video] live.mkv at 0:0{n}.000" for n in range(stamps)
    ]


def test_video_starting_late_is_sampled_over_its_own_length(tmp_path, monkeypatch):
    from fractions import Fraction

    av = pytest.importorskip("av")
    monkeypatch.setattr(config, "VIDEO_FRAME_INTERVAL_S", 1.0)
    path = tmp_path / "cut.mkv"
    # A cut or remuxed segment: frames keep their original times, 100 s in.
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate = 10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.codec_context.time_base = Fraction(1, 10)
        for i in range(30):
            frame = av.VideoFrame.from_ndarray(
                np.full((48, 64, 3), i * 8, dtype = np.uint8), format = "rgb24"
            )
            frame.pts, frame.time_base = 1000 + i, Fraction(1, 10)
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)
    assert [i.text for i in media.items(str(path), "cut.mkv")] == [
        "[Video] cut.mkv at 0:00.000",
        "[Video] cut.mkv at 0:01.000",
        "[Video] cut.mkv at 0:02.000",
    ]


def test_video_labels_use_decoded_frame_times_relative_to_stream_start(
    tmp_path, monkeypatch, stub_media
):
    from fractions import Fraction

    av = pytest.importorskip("av")
    monkeypatch.setattr(config, "VIDEO_FRAME_INTERVAL_S", 1.2)
    monkeypatch.setattr(config, "VIDEO_MAX_FRAMES", 3)
    path = tmp_path / "sparse.mkv"
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate = 10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.codec_context.time_base = Fraction(1, 10)
        for i, pts in enumerate((102, 123, 132)):
            frame = av.VideoFrame.from_ndarray(
                np.full((48, 64, 3), i * 80, dtype = np.uint8), format = "rgb24"
            )
            frame.pts, frame.time_base = pts, Fraction(1, 10)
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)

    labels = [item.text for item in media.items(str(path), "sparse.mkv")]
    assert labels[1] == "[Video] sparse.mkv at 0:02.100"
    assert labels == [
        "[Video] sparse.mkv at 0:00.000",
        "[Video] sparse.mkv at 0:02.100",
        "[Video] sparse.mkv at 0:03.000",
    ]
    stored = {"stored_path": str(path), "filename": "sparse.mkv"}
    for stamps in (labels, [f"[Video] sparse.mkv at 0:0{i}" for i in range(3)]):
        rows = [{"text": stamp, "kind": "video"} for stamp in stamps]
        vectors, _ = reembed._media_vectors(rows, stored, None, None)
        assert len(vectors) == 3


def test_portrait_phone_video_frames_are_upright(tmp_path):
    import struct

    from PIL import Image

    pytest.importorskip("av")
    path = tmp_path / "phone.mp4"
    _mp4(path, seconds = 1)
    data = bytearray(path.read_bytes())
    # tkhd version 0: the display matrix sits 40 bytes after the version/flags word.
    at = data.find(b"tkhd") + 4 + 40
    data[at : at + 36] = struct.pack(">9i", 0, 0x10000, 0, -0x10000, 0, 0, 0, 0, 0x40000000)
    path.write_bytes(data)
    with Image.open(io.BytesIO(media.items(str(path), "phone.mp4")[0].jpeg)) as frame:
        assert frame.size == (48, 64)


def test_oversized_video_frames_are_refused_before_decoding(tmp_path, monkeypatch):
    monkeypatch.setattr(media, "_MAX_PIXELS", 64 * 48 - 1)
    with pytest.raises(ValueError, match = "megapixel"):
        media.items(_mp4(tmp_path / "big.mp4", seconds = 1), "big.mp4")


def test_disguised_eps_is_not_decoded(tmp_path):
    path = tmp_path / "photo.png"
    path.write_bytes(b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 10 10\nshowpage\n")
    from PIL import UnidentifiedImageError

    with pytest.raises(UnidentifiedImageError):
        media.items(str(path), "photo.png")


def test_projector_download_failure_is_unsupported(tmp_path, monkeypatch):
    import huggingface_hub

    snap = tmp_path / "models--unsloth--embeddinggemma-2-GGUF" / "snapshots" / "abc"
    snap.mkdir(parents = True)
    model = snap / "embeddinggemma-2-Q8_0.gguf"
    model.write_bytes(b"x")

    def dropped(*a, **k):
        raise ConnectionError("Connection reset by peer")

    monkeypatch.setattr(huggingface_hub, "list_repo_files", lambda *a, **k: ["mmproj-Q8_0.gguf"])
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", dropped)
    backend = LlamaServerBackend.__new__(LlamaServerBackend)
    with pytest.raises(media.MediaEmbeddingUnsupported, match = "Could not download"):
        backend._resolve_mmproj(str(model))


def test_color_keyed_png_keeps_its_content(tmp_path):
    from PIL import Image

    path = tmp_path / "keyed.png"
    image = Image.new("RGB", (64, 64), (0, 0, 0))
    image.paste((200, 0, 0), (16, 16, 48, 48))
    image.save(path, transparency = (0, 0, 0))
    with Image.open(io.BytesIO(media.items(str(path), "keyed.png")[0].jpeg)) as out:
        assert out.getpixel((2, 2))[0] > 240 and out.getpixel((32, 32))[0] > 150


def test_transparent_image_keeps_its_content(tmp_path):
    from PIL import Image

    path = tmp_path / "logo.png"
    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    image.paste((0, 0, 0, 255), (16, 16, 48, 48))
    image.save(path)
    with Image.open(io.BytesIO(media.items(str(path), "logo.png")[0].jpeg)) as out:
        assert out.getpixel((2, 2))[0] > 240 and out.getpixel((32, 32))[0] < 16


def test_media_exts_stay_out_of_linked_folder_extensions():
    assert not (config.MEDIA_SOURCE_EXTS & config.UPLOAD_EXTS)
    assert ".png" in config.MEDIA_SOURCE_EXTS and ".mp4" in config.MEDIA_SOURCE_EXTS


def test_image_ingests_as_one_image_chunk(rag_home, stub_media, tmp_path):
    path = _png(tmp_path / "beach.png")
    scope = store.kb_scope("K1")
    doc_id, job_id = ingestion.start_ingestion(scope, "K1", None, "beach.png", path)
    assert _wait(job_id)["status"] == "completed"
    conn = rag_db.get_connection()
    try:
        doc = store.get_document(conn, doc_id)
        rows = conn.execute(
            "SELECT text, kind FROM chunks WHERE document_id=?", (doc_id,)
        ).fetchall()
    finally:
        conn.close()
    assert doc["status"] == "completed" and doc["embedding_model"] == "llama-server:stub"
    assert [(r["text"], r["kind"]) for r in rows] == [("[Image] beach.png", "image")]
    assert stub_media == [1]


def test_video_ingests_one_chunk_per_frame(rag_home, stub_media, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "VIDEO_FRAME_INTERVAL_S", 1.0)
    path = _mp4(tmp_path / "talk.mp4", seconds = 3)
    scope = store.project_scope("P1")
    doc_id, job_id = ingestion.start_ingestion(scope, None, None, "talk.mp4", path)
    assert _wait(job_id)["status"] == "completed"
    conn = rag_db.get_connection()
    try:
        kinds = [
            r["kind"]
            for r in conn.execute("SELECT kind FROM chunks WHERE document_id=?", (doc_id,))
        ]
    finally:
        conn.close()
    assert kinds == ["video"] * 3


def test_text_only_embedder_fails_media_with_a_clear_message(
    rag_home, stub_embeddings, tmp_path, monkeypatch
):
    from core.rag import captioner

    monkeypatch.setattr(captioner, "vision_endpoint", lambda: None)
    monkeypatch.setattr(media, "items", lambda *a, **k: pytest.fail("decoded a refused upload"))
    monkeypatch.setattr(
        embeddings, "token_counter", lambda *a, **k: pytest.fail("loaded a tokenizer to refuse")
    )
    path = _png(tmp_path / "x.png")
    doc_id, job_id = ingestion.start_ingestion(store.kb_scope("K1"), "K1", None, "x.png", path)
    status = _wait(job_id)
    assert status["status"] == "failed"
    assert "EmbeddingGemma 2" in status["error"]


def test_upload_routes_accept_media(rag_home):
    from routes import rag as rag_routes

    class _Up:
        filename = "photo.JPG"
        file = io.BytesIO(b"\xff\xd8\xff" + b"0" * 64)

    stored, name, _ = rag_routes._resolve_document_upload(_Up(), None, config.MEDIA_SOURCE_EXTS)
    assert name == "photo.JPG" and stored.endswith(".jpg")
    from fastapi import HTTPException

    class _Bad:
        filename = "tool.exe"
        file = io.BytesIO(b"MZ")

    with pytest.raises(HTTPException):
        rag_routes._resolve_document_upload(_Bad(), None, config.MEDIA_SOURCE_EXTS)


@pytest.mark.parametrize("kind", ["image", "video"])
def test_chat_rag_upload_indexes_media_in_the_thread(rag_home, stub_media, tmp_path, kind):
    from fastapi import UploadFile
    from routes import rag as rag_routes

    path = Path(_png(tmp_path / "beach.png") if kind == "image" else _mp4(tmp_path / "beach.mp4"))
    with path.open("rb") as handle:
        result = rag_routes.upload_thread_document(
            "T1",
            file = UploadFile(file = handle, filename = path.name),
            native_path_lease = None,
            relative_path = None,
            ocr = None,
            caption = None,
            subject = "test",
        )
    assert _wait(result["jobId"])["status"] == "completed"
    conn = rag_db.get_connection()
    try:
        scope = store.thread_scope("T1")
        documents = store.list_documents(conn, scope)
        assert [doc["id"] for doc in documents] == [result["documentId"]]
        rows = conn.execute(
            "SELECT kind FROM chunks WHERE document_id=?", (result["documentId"],)
        ).fetchall()
        assert rows and all(row["kind"] == kind for row in rows)
        assert store.search_lexical(conn, scope, "beach", 10)
        assert not store.search_lexical(conn, store.thread_scope("T2"), "beach", 10)
    finally:
        conn.close()


def test_reembed_reloads_pixels_for_media_documents(rag_home, stub_media, tmp_path):
    path = _png(tmp_path / "chart.png")
    scope = store.kb_scope("K1")
    doc_id, job_id = ingestion.start_ingestion(scope, "K1", None, "chart.png", path)
    assert _wait(job_id)["status"] == "completed"
    conn = rag_db.get_connection()
    try:
        rows = conn.execute(
            "SELECT id, text, kind FROM chunks WHERE document_id=?", (doc_id,)
        ).fetchall()
        stored = conn.execute(
            "SELECT stored_path, filename FROM documents WHERE id=?", (doc_id,)
        ).fetchone()
    finally:
        conn.close()
    stub_media.clear()
    vectors, identity = reembed._media_vectors(rows, stored, None, None)
    assert identity == "llama-server:stub" and len(vectors) == 1 and stub_media == [1]


def test_reembed_falls_back_to_label_text_without_a_media_embedder(
    rag_home, stub_media, tmp_path, monkeypatch
):
    path = _png(tmp_path / "chart.png")
    doc_id, job_id = ingestion.start_ingestion(store.kb_scope("K1"), "K1", None, "chart.png", path)
    assert _wait(job_id)["status"] == "completed"

    def refuse(images, *, model_name = None):
        raise media.MediaEmbeddingUnsupported()

    monkeypatch.setattr(embeddings, "encode_media_with_identity", refuse)
    conn = rag_db.get_connection()
    try:
        rows = conn.execute(
            "SELECT id, text, kind FROM chunks WHERE document_id=?", (doc_id,)
        ).fetchall()
        stored = conn.execute(
            "SELECT stored_path, filename FROM documents WHERE id=?", (doc_id,)
        ).fetchone()
    finally:
        conn.close()
    assert reembed._media_vectors(rows, stored, None, None) == (None, None)


def test_reembed_keeps_frames_with_their_stored_timestamps(
    rag_home, stub_media, tmp_path, monkeypatch
):
    monkeypatch.setattr(config, "VIDEO_FRAME_INTERVAL_S", 1.0)
    monkeypatch.setattr(config, "VIDEO_MAX_FRAMES", 2)
    path = _mp4(tmp_path / "talk.mp4", seconds = 3)
    doc_id, job_id = ingestion.start_ingestion(store.kb_scope("K1"), "K1", None, "talk.mp4", path)
    assert _wait(job_id)["status"] == "completed"
    conn = rag_db.get_connection()
    try:
        rows = conn.execute(
            "SELECT id, text, kind FROM chunks WHERE document_id=? ORDER BY chunk_index", (doc_id,)
        ).fetchall()
        stored = conn.execute(
            "SELECT stored_path, filename FROM documents WHERE id=?", (doc_id,)
        ).fetchone()
    finally:
        conn.close()
    assert [r["text"] for r in rows] == [
        "[Video] talk.mp4 at 0:00.000",
        "[Video] talk.mp4 at 0:01.500",
    ]
    monkeypatch.setattr(config, "VIDEO_FRAME_INTERVAL_S", 2.0)
    assert reembed._media_vectors(rows, stored, None, None) == (None, None)
    monkeypatch.setattr(config, "VIDEO_FRAME_INTERVAL_S", 1.0)
    vectors, _ = reembed._media_vectors(rows, stored, None, None)
    assert len(vectors) == 2


def test_reembed_reads_frame_times_after_a_file_name_that_contains_one(
    rag_home, stub_media, tmp_path, monkeypatch
):
    monkeypatch.setattr(config, "VIDEO_FRAME_INTERVAL_S", 1.0)
    monkeypatch.setattr(config, "VIDEO_MAX_FRAMES", 2)
    name = "Finish at 0:12.345: replay.mp4"
    path = _mp4(tmp_path / "replay.mp4", seconds = 3)
    doc_id, job_id = ingestion.start_ingestion(store.kb_scope("K1"), "K1", None, name, path)
    assert _wait(job_id)["status"] == "completed"
    conn = rag_db.get_connection()
    try:
        rows = conn.execute(
            "SELECT id, text, kind FROM chunks WHERE document_id=? ORDER BY chunk_index", (doc_id,)
        ).fetchall()
        stored = conn.execute(
            "SELECT stored_path, filename FROM documents WHERE id=?", (doc_id,)
        ).fetchone()
    finally:
        conn.close()
    assert rows[0]["text"] == f"[Video] {name} at 0:00.000"
    vectors, _ = reembed._media_vectors(rows, stored, None, None)
    assert len(vectors) == 2
    # Rows written before millisecond labels hold the requested sample time.
    legacy = [
        {"text": f"[Video] {name} at {item.sample_stamp}", "kind": "video"}
        for item in media.items(path, name)
    ]
    vectors, _ = reembed._media_vectors(legacy, stored, None, None)
    assert len(vectors) == 2
    # A linked-folder rename updates the filename but leaves rows indexed under the old one.
    for old_name, new_name in (("replay.mp4", name), ("replay.mp4 copy", "replay.mp4")):
        before_rename = [
            {"text": row["text"].replace(name, old_name), "kind": "video"} for row in rows
        ]
        renamed = {"stored_path": stored["stored_path"], "filename": new_name}
        vectors, _ = reembed._media_vectors(before_rename, renamed, None, None)
        assert len(vectors) == 2
    monkeypatch.setattr(config, "VIDEO_FRAME_INTERVAL_S", 2.0)
    assert reembed._media_vectors(rows, stored, None, None) == (None, None)


def test_pick_mmproj_prefers_configured_variant(monkeypatch):
    monkeypatch.setattr(config, "EMBED_MMPROJ_VARIANT", "Q8_0")
    names = ["m-F16.gguf", "mmproj-F16.gguf", "mmproj-Q8_0.gguf", "mmproj-BF16.gguf"]
    assert LlamaServerBackend._pick_mmproj(names) == "mmproj-Q8_0.gguf"
    monkeypatch.setattr(config, "EMBED_MMPROJ_VARIANT", "Q4_0")
    assert LlamaServerBackend._pick_mmproj(names) == "mmproj-F16.gguf"
    assert LlamaServerBackend._pick_mmproj(["model-F16.gguf"]) is None


def test_build_cmd_adds_mmproj_only_when_given(monkeypatch):
    backend = LlamaServerBackend.__new__(LlamaServerBackend)
    monkeypatch.setattr(LlamaServerBackend, "_help_text", staticmethod(lambda binary: ""))
    plain = backend._build_cmd("llama-server", "m.gguf", 1, use_gpu = False, pooling = "mean")
    assert "--mmproj" not in plain
    with_proj = backend._build_cmd(
        "llama-server", "m.gguf", 1, use_gpu = False, pooling = "mean", mmproj = "p.gguf"
    )
    assert with_proj[-2:] == ["--mmproj", "p.gguf"]


def test_resolve_mmproj_finds_projector_in_snapshot(tmp_path):
    snap = tmp_path / "models--unsloth--embeddinggemma-2-GGUF" / "snapshots" / "abc"
    (snap / "sub").mkdir(parents = True)
    model = snap / "sub" / "embeddinggemma-2-F16.gguf"
    model.write_bytes(b"x")
    (snap / "mmproj-Q8_0.gguf").write_bytes(b"x")
    backend = LlamaServerBackend.__new__(LlamaServerBackend)
    assert backend._resolve_mmproj(str(model), fetch = False) == str(snap / "mmproj-Q8_0.gguf")


def test_resolve_mmproj_local_dir_without_projector(tmp_path):
    model = tmp_path / "bge.gguf"
    model.write_bytes(b"x")
    backend = LlamaServerBackend.__new__(LlamaServerBackend)
    assert backend._resolve_mmproj(str(model), fetch = False) is None
    with pytest.raises(media.MediaEmbeddingUnsupported):
        backend._resolve_mmproj(str(model))


def test_local_gguf_never_takes_a_projector_from_a_subfolder(tmp_path):
    model = tmp_path / "Qwen3-Embedding-0.6B-Q8_0.gguf"
    model.write_bytes(b"x")
    (tmp_path / "gemma-3-vision").mkdir()
    (tmp_path / "gemma-3-vision" / "mmproj-gemma-3-4b-it-F16.gguf").write_bytes(b"x")
    backend = LlamaServerBackend.__new__(LlamaServerBackend)
    assert backend._resolve_mmproj(str(model), fetch = False) is None
    beside = tmp_path / "mmproj-Qwen3-Embedding-0.6B-F16.gguf"
    beside.write_bytes(b"x")
    assert backend._resolve_mmproj(str(model), fetch = False) == str(beside)


def test_fetched_projector_lands_in_the_model_snapshot(tmp_path, monkeypatch):
    import huggingface_hub

    repo = tmp_path / "models--unsloth--embeddinggemma-2-GGUF"
    snap = repo / "snapshots" / "aaa"
    snap.mkdir(parents = True)
    model = snap / "embeddinggemma-2-Q8_0.gguf"
    model.write_bytes(b"x")
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("aaa")

    def download(
        repo_id,
        filename,
        revision = None,
        cache_dir = None,
        **_,
    ):
        commit = revision or "bbb"
        root = Path(cache_dir) / f"models--{repo_id.replace('/', '--')}"
        (root / "snapshots" / commit).mkdir(parents = True, exist_ok = True)
        (root / "snapshots" / commit / filename).write_bytes(b"x")
        if revision is None:
            (root / "refs" / "main").write_text(commit)
        return str(root / "snapshots" / commit / filename)

    monkeypatch.setattr(huggingface_hub, "list_repo_files", lambda *a, **k: ["mmproj-Q8_0.gguf"])
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    backend = LlamaServerBackend.__new__(LlamaServerBackend)
    fetched = backend._resolve_mmproj(str(model))
    assert backend._resolve_mmproj(str(model), fetch = False) == fetched
    assert (repo / "refs" / "main").read_text() == "aaa"


def _fake_backend(monkeypatch, *, mmproj):
    backend = LlamaServerBackend()
    backend._model_path, backend._model_repo, backend._model_pooling = "m.gguf", "r", "mean"
    backend._mmproj_path = mmproj
    posted, restarts = [], []
    monkeypatch.setattr(backend, "_ensure_ready", lambda model_name = None: None)
    monkeypatch.setattr(backend, "_restart", lambda model_name = None: restarts.append(1))
    monkeypatch.setattr(
        backend,
        "_server_props",
        lambda: {"media_marker": "<__media_x__>", "modalities": {"vision": True}},
    )

    def post(
        path,
        payload,
        model_name = None,
    ):
        posted.append((path, payload))
        return [{"index": i, "embedding": [[3.0, 4.0]]} for i in range(len(payload["content"]))]

    monkeypatch.setattr(backend, "_post_active", post)
    return backend, posted, restarts


def test_encode_media_posts_server_marker_and_normalizes(monkeypatch):
    backend, posted, restarts = _fake_backend(monkeypatch, mmproj = "p.gguf")
    out = backend.encode_media([b"a", b"b"])
    assert restarts == []
    path, payload = posted[0]
    assert path == "/embeddings"
    assert [c["prompt_string"] for c in payload["content"]] == ["<__media_x__>"] * 2
    np.testing.assert_allclose(out, [[0.6, 0.8], [0.6, 0.8]], rtol = 1e-6)
    backend._shutdown()


def test_encode_media_refusal_leaves_the_text_server_alone(monkeypatch):
    backend, posted, restarts = _fake_backend(monkeypatch, mmproj = None)

    def refuse(path, *, fetch = True):
        raise media.MediaEmbeddingUnsupported()

    monkeypatch.setattr(backend, "_resolve_mmproj", refuse)
    with pytest.raises(media.MediaEmbeddingUnsupported):
        backend.encode_media([b"a"])
    assert restarts == [] and posted == [] and backend._media_wanted is False
    backend._shutdown()


def test_first_projector_download_does_not_hold_the_text_lock(monkeypatch):
    import threading

    backend, posted, restarts = _fake_backend(monkeypatch, mmproj = None)
    free = []

    def lock_is_free():
        if backend._serve_lock.acquire(timeout = 1):
            backend._serve_lock.release()
            free.append(True)
        else:
            free.append(False)

    def fetch(path, *, fetch = True):
        probe = threading.Thread(target = lock_is_free)
        probe.start()
        probe.join()
        raise media.MediaEmbeddingUnsupported()

    monkeypatch.setattr(backend, "_resolve_mmproj", fetch)
    with pytest.raises(media.MediaEmbeddingUnsupported):
        backend.encode_media([b"a"])
    # One fetch, outside the lock: a failed download is not retried while text waits.
    assert free == [True]
    backend._shutdown()


def test_unreachable_hub_is_unsupported_so_reembed_keeps_the_label(tmp_path, monkeypatch):
    import huggingface_hub

    snap = tmp_path / "models--unsloth--embeddinggemma-300m-GGUF" / "snapshots" / "abc"
    snap.mkdir(parents = True)
    model = snap / "embeddinggemma-300m-Q8_0.gguf"
    model.write_bytes(b"x")

    def offline(*a, **k):
        raise ConnectionError("[Errno 111] Connection refused")

    monkeypatch.setattr(huggingface_hub, "list_repo_files", offline)
    backend = LlamaServerBackend.__new__(LlamaServerBackend)
    with pytest.raises(media.MediaEmbeddingUnsupported, match = "Could not reach Hugging Face"):
        backend._resolve_mmproj(str(model))


def test_a_projector_that_will_not_load_leaves_text_serving(monkeypatch):
    backend = LlamaServerBackend.__new__(LlamaServerBackend)
    backend._media_wanted, backend._mmproj_path = True, None
    monkeypatch.setattr(backend, "_use_gpu", lambda: False)
    starts = []

    def spawn_once(use_gpu, model_name = None):
        backend._mmproj_path = "mmproj-Q8_0.gguf" if backend._media_wanted else None
        starts.append(backend._mmproj_path)
        if backend._mmproj_path:
            raise RuntimeError("llama-server exited: failed to load the projector")

    monkeypatch.setattr(backend, "_spawn_once", spawn_once)
    backend._spawn()
    assert starts == ["mmproj-Q8_0.gguf", None] and backend._media_wanted is False


def test_a_start_that_fails_before_the_projector_is_not_retried_forever(monkeypatch):
    backend = LlamaServerBackend.__new__(LlamaServerBackend)
    backend._media_wanted, backend._mmproj_path, backend._force_cpu = (
        True,
        "mmproj-Q8_0.gguf",
        False,
    )
    monkeypatch.setattr(backend, "_use_gpu", lambda: False)

    def missing_binary(use_gpu, model_name = None):
        raise RuntimeError("llama-server binary not found")

    monkeypatch.setattr(backend, "_spawn_once", missing_binary)
    with pytest.raises(RuntimeError, match = "binary not found"):
        backend._spawn()


def test_a_broken_projector_is_unsupported_once_and_not_retried(monkeypatch):
    backend, posted, restarts = _fake_backend(monkeypatch, mmproj = None)
    monkeypatch.setattr(backend, "_resolve_mmproj", lambda path, *, fetch = True: "p.gguf")

    def restart_falls_back(model_name = None):
        # What _spawn does when the projector will not load: text comes back without it.
        restarts.append(1)
        backend._media_wanted = False

    monkeypatch.setattr(backend, "_restart", restart_falls_back)
    for _ in range(2):
        with pytest.raises(media.MediaEmbeddingUnsupported, match = "projector could not be loaded"):
            backend.encode_media([b"a"])
    assert restarts == [1] and posted == []
    backend._shutdown()


def test_a_new_llama_cpp_build_gets_another_projector_try(monkeypatch):
    import utils.llama_cpp_path_settings as path_settings

    backend = LlamaServerBackend()
    backend._mmproj_broken, backend._binary_path_revision = "m.gguf", 1
    monkeypatch.setattr(path_settings, "custom_llama_cpp_path_revision", lambda: 2)
    monkeypatch.setattr(backend, "_current", lambda model_name = None: False)
    monkeypatch.setattr(backend, "_kill_process", lambda: None)
    monkeypatch.setattr(backend, "_spawn", lambda model_name = None: None)
    backend._ensure_ready()
    assert backend._mmproj_broken is None
    backend._shutdown()


def test_media_follows_a_backend_retired_mid_document(monkeypatch):
    old = LlamaServerBackend.__new__(LlamaServerBackend)
    new = LlamaServerBackend.__new__(LlamaServerBackend)
    old._closed = True

    def unloaded(images, *, model_name = None):
        raise RuntimeError("llama-server embedding backend was unloaded")

    monkeypatch.setattr(old, "encode_media", unloaded)
    monkeypatch.setattr(new, "encode_media", lambda images, *, model_name = None: [[1.0]])
    monkeypatch.setattr(new, "served_embedding_identity", lambda: None)
    backends = iter([old, new])
    monkeypatch.setattr(embeddings, "_get_backend", lambda model_name = None: next(backends))
    monkeypatch.setattr(embeddings, "_backend_choice", lambda *a: "llama-server")
    monkeypatch.setattr(embeddings, "_identity", lambda *a: "llama-server:x")
    assert embeddings.encode_media_with_identity([b"a"]) == ([[1.0]], "llama-server:x")


def test_frontend_media_list_matches_backend():
    import re
    from pathlib import Path

    policy = (
        Path(__file__).resolve().parents[2]
        / "frontend/src/features/rag/components/source-drop-policy.ts"
    ).read_text(encoding = "utf-8")
    block = re.search(r"RAG_MEDIA_SOURCE_EXTENSIONS = \[(.*?)\]", policy, re.S).group(1)
    assert set(re.findall(r'"(\.[a-z0-9]+)"', block)) == set(config.MEDIA_SOURCE_EXTS)


def test_build_cmd_pins_the_image_token_budget_per_device(monkeypatch):
    monkeypatch.setattr(
        LlamaServerBackend, "_help_text", staticmethod(lambda b: "--image-max-tokens N")
    )
    monkeypatch.setattr(config, "EMBED_IMAGE_TOKENS", "")
    backend = LlamaServerBackend.__new__(LlamaServerBackend)
    cpu = backend._build_cmd("bin", "m.gguf", 1, use_gpu = False, pooling = "mean", mmproj = "p.gguf")
    gpu = backend._build_cmd("bin", "m.gguf", 1, use_gpu = True, pooling = "mean", mmproj = "p.gguf")
    assert cpu[-4:] == ["--image-min-tokens", "70", "--image-max-tokens", "70"]
    assert gpu[-4:] == ["--image-min-tokens", "280", "--image-max-tokens", "280"]
    monkeypatch.setattr(config, "EMBED_IMAGE_TOKENS", "140")
    assert backend._build_cmd("bin", "m.gguf", 1, use_gpu = False, mmproj = "p.gguf")[-1] == "140"
    assert "--image-max-tokens" not in backend._build_cmd("bin", "m.gguf", 1, use_gpu = False)
    monkeypatch.setattr(LlamaServerBackend, "_help_text", staticmethod(lambda b: "usage"))
    assert "--image-max-tokens" not in backend._build_cmd(
        "bin", "m.gguf", 1, use_gpu = False, mmproj = "p"
    )


def test_projector_spawn_failure_restores_the_text_server(monkeypatch):
    backend, posted, restarts = _fake_backend(monkeypatch, mmproj = None)
    monkeypatch.setattr(backend, "_resolve_mmproj", lambda path, *, fetch = True: "p.gguf")
    calls = []

    def restart(model_name = None):
        calls.append(backend._media_wanted)
        if backend._media_wanted:
            raise RuntimeError("llama-server embedder failed to become healthy")

    monkeypatch.setattr(backend, "_restart", restart)
    with pytest.raises(RuntimeError):
        backend.encode_media([b"a"])
    assert calls == [True, False] and backend._media_wanted is False and posted == []
    backend._shutdown()


def test_video_playlists_are_never_followed(tmp_path):
    pytest.importorskip("av")
    _mp4(tmp_path / "secret.mp4")
    (tmp_path / "list.mp4").write_text("ffconcat version 1.0\nfile secret.mp4\n")
    (tmp_path / "hls.mp4").write_text(
        "#EXTM3U\n#EXT-X-TARGETDURATION:10\n#EXTINF:2,\nsecret.mp4\n#EXT-X-ENDLIST\n"
    )
    for name in ("list.mp4", "hls.mp4"):
        with pytest.raises(ValueError, match = "not an MP4"):
            media.items(str(tmp_path / name), name)


def test_mislabeled_container_still_opens(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "VIDEO_FRAME_INTERVAL_S", 1.0)
    src = _mp4(tmp_path / "clip.mp4", seconds = 2)
    renamed = tmp_path / "clip.webm"
    renamed.write_bytes(Path(src).read_bytes())
    assert len(media.items(str(renamed), "clip.webm")) == 2


def test_text_only_embedder_describes_media_with_the_loaded_vision_chat_model(
    rag_home, stub_embeddings, tmp_path, monkeypatch
):
    from core.rag import captioner

    monkeypatch.setattr(captioner, "vision_endpoint", lambda: ("http://127.0.0.1:1", "local"))
    monkeypatch.setattr(captioner, "describe_image", lambda jpeg, ep: "A red circle on white.")
    monkeypatch.setattr(
        embeddings, "encode_media_with_identity", lambda *a, **k: pytest.fail("pixel path used")
    )
    path = _png(tmp_path / "logo.png")
    doc_id, job_id = ingestion.start_ingestion(store.kb_scope("K1"), "K1", None, "logo.png", path)
    assert _wait(job_id)["status"] == "completed"
    conn = rag_db.get_connection()
    try:
        rows = conn.execute(
            "SELECT text, kind FROM chunks WHERE document_id=?", (doc_id,)
        ).fetchall()
        assert store.search_lexical(conn, store.kb_scope("K1"), "circle", 5)
    finally:
        conn.close()
    assert [(r["text"], r["kind"]) for r in rows] == [
        ("[Image] logo.png: A red circle on white.", "image")
    ]


def test_projector_is_dropped_after_media_goes_quiet(monkeypatch):
    monkeypatch.setattr(config, "MEDIA_PROJECTOR_IDLE_S", 1.0)
    backend, posted, restarts = _fake_backend(monkeypatch, mmproj = "p.gguf")
    backend._media_wanted = True
    monkeypatch.setattr(backend, "_process_alive", lambda: True)
    monkeypatch.setattr(backend, "_current", lambda model_name = None: True)
    backend.encode_media([b"a"])
    deadline = time.time() + 15
    while backend._media_wanted and time.time() < deadline:
        time.sleep(0.1)
    assert backend._media_wanted is False and restarts == [1]
    backend._shutdown()


def test_a_model_without_projector_is_not_asked_again(monkeypatch):
    backend, posted, restarts = _fake_backend(monkeypatch, mmproj = None)
    calls = []

    def none(path, *, fetch = True):
        calls.append(path)
        raise media.MediaEmbeddingUnsupported()

    monkeypatch.setattr(backend, "_resolve_mmproj", none)
    for _ in range(2):
        with pytest.raises(media.MediaEmbeddingUnsupported):
            backend.encode_media([b"a"])
    assert calls == ["m.gguf"] and restarts == [] and posted == []
    backend._shutdown()


def test_default_embedder_is_text_only_and_never_loads_a_projector():
    assert "embeddinggemma" not in config.DEFAULT_EMBEDDING_MODEL.lower()
    backend = LlamaServerBackend.__new__(LlamaServerBackend)
    assert "--mmproj" not in backend._build_cmd("bin", "m.gguf", 1, use_gpu = True)


def test_no_projector_memory_is_per_model_not_per_running_server(monkeypatch):
    backend, posted, restarts = _fake_backend(monkeypatch, mmproj = None)
    backend._no_projector.add("bge.gguf")
    backend._model_path = "bge.gguf"

    def serve_gemma(model_name = None):
        backend._model_path = "gemma.gguf"

    def resolve(path, *, fetch = True):
        assert path == "gemma.gguf"
        return "mmproj.gguf"

    def restart(model_name = None):
        backend._mmproj_path = "mmproj.gguf"

    monkeypatch.setattr(backend, "_ensure_ready", serve_gemma)
    monkeypatch.setattr(backend, "_resolve_mmproj", resolve)
    monkeypatch.setattr(backend, "_restart", restart)
    monkeypatch.setattr(backend, "_watch_projector", lambda: None)
    assert backend.encode_media([b"a"], model_name = "gemma").shape == (1, 2)
    backend._shutdown()


def test_a_failed_projector_download_is_retried(monkeypatch):
    backend, posted, restarts = _fake_backend(monkeypatch, mmproj = None)
    calls = []

    def flaky(path, *, fetch = True):
        calls.append(path)
        raise media.MediaEmbeddingUnsupported("Could not download the r vision projector: reset")

    monkeypatch.setattr(backend, "_resolve_mmproj", flaky)
    for _ in range(2):
        with pytest.raises(media.MediaEmbeddingUnsupported):
            backend.encode_media([b"a"])
    assert calls == ["m.gguf", "m.gguf"]
    backend._shutdown()


def test_projector_failure_keeps_its_message_without_a_vision_chat_model(
    rag_home, stub_media, tmp_path, monkeypatch
):
    from core.rag import captioner

    monkeypatch.setattr(captioner, "vision_endpoint", lambda: None)

    def refuse(images, *, model_name = None):
        raise media.MediaEmbeddingUnsupported(media.PROJECTOR_FAILED_MESSAGE)

    monkeypatch.setattr(embeddings, "encode_media_with_identity", refuse)
    path = _png(tmp_path / "x.png")
    doc_id, job_id = ingestion.start_ingestion(store.kb_scope("K1"), "K1", None, "x.png", path)
    status = _wait(job_id)
    assert status["status"] == "failed" and status["error"] == media.PROJECTOR_FAILED_MESSAGE


def test_described_video_frames_reembed_from_pixels(
    rag_home, stub_embeddings, tmp_path, monkeypatch
):
    from core.rag import captioner

    monkeypatch.setattr(config, "VIDEO_FRAME_INTERVAL_S", 1.0)
    monkeypatch.setattr(config, "VIDEO_MAX_FRAMES", 2)
    monkeypatch.setattr(embeddings, "media_embedding_possible", lambda model_name = None: False)
    monkeypatch.setattr(captioner, "vision_endpoint", lambda: ("http://127.0.0.1:1", "local"))
    monkeypatch.setattr(captioner, "describe_image", lambda jpeg, ep: "A man at 3:00: a desk.")
    path = _mp4(tmp_path / "talk.mp4", seconds = 3)
    doc_id, job_id = ingestion.start_ingestion(store.kb_scope("K1"), "K1", None, "talk.mp4", path)
    assert _wait(job_id)["status"] == "completed"
    conn = rag_db.get_connection()
    try:
        rows = conn.execute(
            "SELECT id, text, kind FROM chunks WHERE document_id=? ORDER BY chunk_index", (doc_id,)
        ).fetchall()
        stored = conn.execute(
            "SELECT stored_path, filename FROM documents WHERE id=?", (doc_id,)
        ).fetchone()
    finally:
        conn.close()
    assert rows[1]["text"] == "[Video] talk.mp4 at 0:01.500: A man at 3:00: a desk."
    monkeypatch.setattr(
        embeddings,
        "encode_media_with_identity",
        lambda images, *, model_name = None: (np.ones((len(images), 4), np.float32), "gemma"),
    )
    vectors, identity = reembed._media_vectors(rows, stored, None, None)
    assert identity == "gemma" and len(vectors) == 2


def test_idle_drop_stops_a_model_that_took_over_instead_of_reloading_the_old_one(monkeypatch):
    monkeypatch.setattr(config, "MEDIA_PROJECTOR_IDLE_S", 1.0)
    backend, posted, restarts = _fake_backend(monkeypatch, mmproj = "p.gguf")
    backend._media_wanted = True
    monkeypatch.setattr(backend, "_process_alive", lambda: True)
    monkeypatch.setattr(backend, "_current", lambda model_name = None: model_name == "B")
    kills = []
    monkeypatch.setattr(backend, "_kill_process", lambda: kills.append(1))
    backend.encode_media([b"a"], model_name = "A")
    deadline = time.time() + 15
    while backend._media_wanted and time.time() < deadline:
        time.sleep(0.1)
    assert backend._media_wanted is False and restarts == [] and kills == [1]
    backend._shutdown()


def test_media_fails_when_the_vision_chat_model_describes_nothing(
    rag_home, stub_embeddings, tmp_path, monkeypatch
):
    from core.rag import captioner

    monkeypatch.setattr(embeddings, "media_embedding_possible", lambda model_name = None: False)
    monkeypatch.setattr(captioner, "vision_endpoint", lambda: ("http://127.0.0.1:1", "local"))
    monkeypatch.setattr(captioner, "describe_image", lambda jpeg, ep: None)
    path = _png(tmp_path / "logo.png")
    doc_id, job_id = ingestion.start_ingestion(store.kb_scope("K1"), "K1", None, "logo.png", path)
    status = _wait(job_id)
    assert status["status"] == "failed" and status["error"] == media.DESCRIBE_FAILED_MESSAGE
