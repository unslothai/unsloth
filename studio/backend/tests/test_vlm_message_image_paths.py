# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Managed accounts may only name image files they may read."""

import base64
import io
import os

import pytest
from datasets import Dataset

from auth import policy
from utils import hf_cache_settings
from utils.account_context import AccountContext, run_as
from utils.paths import storage_roots

ALICE = AccountContext("a" * 32, "alice")


@pytest.fixture(autouse = True)
def guarded(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    monkeypatch.setattr(policy, "installation_is_multi_user", lambda: True)
    cache = tmp_path / "hub-cache"
    cache.mkdir()
    monkeypatch.setattr(hf_cache_settings, "active_hf_hub_cache", lambda: str(cache))
    monkeypatch.setattr(hf_cache_settings, "known_hf_hub_caches", lambda: [cache])


def _png(path):
    from PIL import Image

    path.parent.mkdir(parents = True, exist_ok = True)
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (255, 0, 0)).save(buf, format = "PNG")
    path.write_bytes(buf.getvalue())
    return str(path)


def _rows(image):
    return [
        {
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "what?"}, image]},
                {"role": "assistant", "content": [{"type": "text", "text": "red"}]},
            ]
        }
    ]


def _format(
    rows,
    account,
    mapping = None,
):
    from utils.datasets.dataset_utils import format_and_template_dataset
    return run_as(
        account,
        format_and_template_dataset,
        rows,
        model_name = "tiny-vlm",
        tokenizer = None,
        is_vlm = True,
        format_type = "auto",
        custom_format_mapping = mapping,
    )


@pytest.mark.parametrize(
    "part",
    [
        lambda p: {"type": "image", "image": p},
        lambda p: {"type": "image", "image": "file://" + p},
        lambda p: {"type": "image_url", "image_url": {"url": p}},
    ],
)
def test_a_managed_account_cannot_name_a_host_image_in_a_messages_row(tmp_path, part):
    secret = _png(tmp_path / "owner-private" / "scan.png")

    result = _format(_rows(part(secret)), ALICE)

    assert result["success"] is False
    assert any("not readable by this account" in error for error in result["errors"])


_URL = "https://example.com/a.png"


def _question(part):
    return [{"role": "user", "content": [part]}]


@pytest.mark.parametrize(
    "row",
    [
        lambda p: _rows({"type": "image", "image": {"url": _URL, "path": p}})[0],
        lambda p: _rows({"type": "image_url", "image_url": {"url": {"path": p}}})[0],
        lambda p: _rows({"type": "image", "image": {"bytes": None, "path": p.encode()}})[0],
        lambda p: _rows({"type": "image", "video": [p, p]})[0],
        lambda p: {**_rows({"type": "image"})[0], "images": [{"url": _URL, "path": p}]},
        lambda p: {
            **_rows({"type": "text", "text": "x"})[0],
            "prompt": _question({"type": "image", "image": p}),
            "completion": [{"role": "assistant", "content": "red"}],
        },
        lambda p: _rows({"type": "audio", "audio": {"url": _URL, "path": p}})[0],
        lambda p: _rows({"type": "audio", "audio": {"bytes": "x", "path": p}})[0],
        lambda p: _rows({"type": "audio", "audio": "", "path": p})[0],
        lambda p: _rows({"type": "image", "image": {"array": [0], "path": p}})[0],
    ],
    ids = [
        "url_beside_path",
        "nested_url",
        "binary_path",
        "video_key",
        "images_column",
        "prompt",
        "audio",
        "audio_bytes_beside_path",
        "audio_empty_beside_path",
        "image_array_beside_path",
    ],
)
def test_every_field_the_collator_opens_is_checked(tmp_path, row):
    secret = _png(tmp_path / "owner-private" / "scan.png")

    result = _format([row(secret)], ALICE)

    assert result["success"] is False
    assert any("not readable by this account" in error for error in result["errors"])


def test_a_video_part_past_the_detection_rows_is_checked(tmp_path):
    secret = _png(tmp_path / "owner-private" / "clip.mp4")
    rows = _rows({"type": "text", "text": "x"}) * 40 + _rows({"type": "video", "video": secret})

    result = _format(rows, ALICE)

    assert result["success"] is False
    assert any("not readable by this account" in error for error in result["errors"])


@pytest.mark.parametrize(
    "part",
    [
        {"type": "image", "image": {"bytes": b"png", "path": "/elsewhere/original.png"}},
        {"type": "image", "image": _URL},
        {"type": "image", "image": "data:image/png;base64,AAAA"},
        {"type": "audio", "audio": {"array": [0.0, 0.1], "path": "/elsewhere/original.wav"}},
        {"type": "audio", "audio": [0.0, 0.1]},
    ],
    ids = ["bytes", "url", "data_url", "waveform_dict", "waveform"],
)
def test_embedded_and_remote_media_still_train(part):
    result = _format(_rows(part), ALICE)

    assert result["success"] is True, result["errors"]


@pytest.mark.parametrize("cell", [lambda p: [p], lambda p: [{"path": p, "bytes": None}]])
@pytest.mark.parametrize(
    "column, text",
    [
        ("answer", "red"),
        ("chat", [{"role": "user", "content": "what?"}, {"role": "assistant", "content": "red"}]),
    ],
)
def test_a_managed_account_cannot_name_a_host_image_in_a_mapped_list(tmp_path, column, text, cell):
    from utils.account_context import OWNER

    secret = _png(tmp_path / "owner-private" / "scan.png")
    rows = Dataset.from_list([{"images": cell(secret), "question": "what?", column: text}])
    mapping = {"images": "image", column: "text"}

    assert _format(rows, ALICE, mapping)["success"] is False
    assert _format(rows, OWNER, mapping)["success"] is True


def test_a_managed_accounts_own_image_still_trains(tmp_path):
    own = run_as(ALICE, lambda: _png(storage_roots.dataset_uploads_root() / "mine.png"))

    result = _format(_rows({"type": "image", "image": own}), ALICE)

    assert result["success"] is True, result["errors"]


def test_a_clip_own_message_videos_resolved_is_not_checked_again(tmp_path, monkeypatch):
    from utils.datasets import format_conversion

    clip = _png(tmp_path / "hub" / "clip.mp4")
    monkeypatch.setattr(format_conversion._HubClips, "resolve", lambda self, path: clip)

    result = _format(_rows({"type": "video", "video": "clips/clip.mp4"}), ALICE)

    assert result["success"] is True, result["errors"]


def test_the_owner_still_names_any_image(tmp_path):
    from utils.account_context import OWNER

    secret = _png(tmp_path / "owner-private" / "scan.png")

    result = _format(_rows({"type": "image", "image": secret}), OWNER)

    assert result["success"] is True, result["errors"]


def _refused(result):
    return result["success"] is False and any(
        "not readable by this account" in error for error in result["errors"]
    )


@pytest.mark.parametrize(
    "row",
    [
        lambda p: _rows({"type": "audio", "audio": {"array": p}})[0],
        lambda p: {**_rows({"type": "image"})[0], "images": {p: 1}},
        lambda p: {**_rows({"type": "image"})[0], "images": [{"bytes": p}]},
        lambda p: _rows({"type": "video_url", "video_url": {"url": p}})[0],
        lambda p: _rows({"type": "input_video", "input_video": p})[0],
    ],
    ids = ["array_name", "column_keys", "bytes_name", "video_url", "input_video"],
)
def test_a_name_kept_in_an_unusual_field_is_checked(tmp_path, row):
    assert _refused(_format([row(_png(tmp_path / "owner-private" / "scan.png"))], ALICE))


@pytest.mark.skipif(os.name == "nt", reason = "Windows trims and folds these names itself")
@pytest.mark.parametrize("kind", ["image", "video", "audio"])
@pytest.mark.parametrize(
    "planted, checked, written",
    [
        ("a.png ", "a.png", "{own}/a.png "),
        ("a\udcff.png", "a\ufffd.png", "file://{own}/a%FF.png"),
        ("up", "scan.png", "{own}/up/../scan.png"),
    ],
    ids = ["padded", "encoded", "parent"],
)
def test_the_name_is_checked_as_the_collator_opens_it(tmp_path, kind, planted, checked, written):
    secret = _png(tmp_path / "owner-private" / "scan.png")
    (tmp_path / "owner-private" / "inner").mkdir()
    own = run_as(ALICE, storage_roots.dataset_uploads_root)
    _png(own / checked)
    target = tmp_path / "owner-private" / "inner" if planted == "up" else secret
    try:
        os.symlink(target, own / planted)
    except (OSError, UnicodeError):
        pytest.skip("this file system cannot hold the name")

    assert _refused(_format(_rows({"type": kind, kind: written.format(own = own)}), ALICE))


@pytest.mark.skipif(os.name == "nt", reason = "ffmpeg opens no drive path written this way")
def test_an_audio_url_is_checked_as_ffmpeg_reads_it(tmp_path):
    secret = _png(tmp_path / "owner-private" / "scan.wav")
    own = run_as(ALICE, storage_roots.dataset_uploads_root)
    _png(own / "a b.wav")
    os.symlink(secret, own / "a%20b.wav")

    assert _refused(_format(_rows({"type": "audio", "audio": f"file://{own}/a%20b.wav"}), ALICE))


@pytest.mark.parametrize("separator", ["#", "?"])
def test_an_audio_drive_url_that_can_open_another_file_is_refused(separator):
    from utils.datasets.format_conversion import _opened_paths
    for name in ("own.wav", "own..wav", "..own.wav"):
        assert len(list(_opened_paths(f"file:///C:/{name}", audio = True))) == 1
    with pytest.raises(PermissionError):
        list(_opened_paths(f"file:///C:/own.wav{separator}/../../other.wav", audio = True))


@pytest.mark.parametrize("kind", ["image", "video", "audio"])
@pytest.mark.parametrize(
    "written",
    [
        "HTTPS://a/{up}{secret}",
        " https://a/{up}{secret}",
        "data:a/{up}{secret}",
        "file://other/{up}{secret}",
        "FILE://{secret}",
    ],
    ids = ["upper", "padded", "data", "host", "upper_file"],
)
def test_a_string_the_collator_does_not_take_for_a_url_is_checked(tmp_path, kind, written):
    secret = _png(tmp_path / "owner-private" / "scan.png")
    text = written.format(up = "../" * 40, secret = secret.lstrip("/"))

    assert _format(_rows({"type": kind, kind: text}), ALICE)["success"] is False


def test_a_name_ffmpeg_reads_as_a_protocol_is_refused(tmp_path):
    secret = _png(tmp_path / "owner-private" / "scan.wav")
    own = run_as(ALICE, lambda: _png(storage_roots.dataset_uploads_root() / "mine.wav"))
    text = f"concat:{secret}|{'../' * 40}{own.lstrip('/')}"

    assert _refused(_format(_rows({"type": "audio", "audio": text}), ALICE))


def test_a_binary_name_is_never_read_as_a_url(tmp_path):
    part = {"type": "image", "image": {"bytes": None, "path": b"https://a/../b.png"}}

    assert _refused(_format(_rows(part), ALICE))


_PLAYLIST = b"#EXTM3U\n#EXTINF:1,\n/elsewhere/clip.aac\n"


def test_an_audio_playlist_is_refused():
    def _write():
        path = storage_roots.dataset_uploads_root() / "clip.wav"
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_bytes(_PLAYLIST)
        return str(path)

    inline = "data:audio/wav;base64," + base64.b64encode(_PLAYLIST).decode()

    for audio in (run_as(ALICE, _write), inline):
        assert _format(_rows({"type": "audio", "audio": audio}), ALICE)["success"] is False


@pytest.mark.parametrize("kind", ["image", "video", "audio"])
@pytest.mark.parametrize("name", ["mine.png", "my photo.png", "näme.png"])
@pytest.mark.parametrize("uri", [False, True])
def test_own_files_still_train_as_names_and_file_urls(kind, name, uri):
    path = run_as(ALICE, lambda: storage_roots.dataset_uploads_root() / name)
    _png(path)
    if uri and kind == "audio" and name != "mine.png":
        pytest.skip("ffmpeg does not decode these, so the file never opened")

    result = _format(_rows({"type": kind, kind: path.as_uri() if uri else str(path)}), ALICE)

    assert result["success"] is True, result["errors"]


def test_inline_audio_still_trains():
    audio = "data:audio/wav;base64," + base64.b64encode(b"RIFF\x24\0\0\0WAVEfmt ").decode()

    assert _format(_rows({"type": "audio", "audio": audio}), ALICE)["success"] is True


@pytest.mark.parametrize(
    "uri",
    [
        "file:///a/b%20c",
        "file://localhost/a",
        "file://host/a",
        "file://C:/a",
        "file:///a?b#c",
        "file:////localhost/a",
        "file://",
    ],
)
def test_file_urls_name_the_file_the_collator_opens(uri):
    vision_utils = pytest.importorskip("unsloth_zoo.vision_utils")
    from utils.datasets.format_conversion import _file_uri_path
    assert _file_uri_path(uri) == vision_utils.resolve_file_uri_to_path(uri)


@pytest.mark.parametrize(
    "row",
    [
        lambda p: {**_rows({"type": "text", "text": "x"})[0], "videos": [p]},
        lambda p: {**_rows({"type": "text", "text": "x"})[0], "videos": [{"video": [p]}]},
        lambda p: {**_rows({"type": "video"})[0], "video": p},
    ],
    ids = ["videos", "frames", "placeholder"],
)
def test_video_columns_are_checked_where_the_collator_opens_them(tmp_path, monkeypatch, row):
    from utils.datasets import format_conversion

    rows = [row(_png(tmp_path / "owner-private" / "clip.mp4"))]
    monkeypatch.setattr(format_conversion, "_READS_VIDEO_COLUMNS", True)
    with pytest.raises(PermissionError):
        run_as(ALICE, format_conversion.require_own_message_images, rows)

    monkeypatch.setattr(format_conversion, "_READS_VIDEO_COLUMNS", False)
    run_as(ALICE, format_conversion.require_own_message_images, rows)


def test_a_video_column_the_collator_ignores_is_left_alone(monkeypatch):
    from utils.datasets import format_conversion

    monkeypatch.setattr(format_conversion, "_READS_VIDEO_COLUMNS", True)
    rows = [{**_rows({"type": "text", "text": "x"})[0], "video": "Holiday, part 1"}]

    run_as(ALICE, format_conversion.require_own_message_images, rows)
