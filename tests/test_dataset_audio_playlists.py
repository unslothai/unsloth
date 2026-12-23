# Unsloth - 2x faster, 60% less VRAM LLM training and finetuning
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Lesser General Public License for more details.
"""An audio clip of a dataset never makes FFmpeg open other files, in the library as in Studio.
Needs no audio package (one test uses PyAV when it is there), so CI always runs it."""

from __future__ import annotations

import ast
import io
import struct
import wave
from pathlib import Path

import pytest

pytest.importorskip("torch")  # importing unsloth needs it

from unsloth import import_fixes  # noqa: E402

_REPO = Path(__file__).resolve().parents[1]
_LIBRARY = _REPO / "unsloth" / "import_fixes.py"
_STUDIO = _REPO / "studio" / "backend" / "utils"
_DASH = (
    b'<?xml version="1.0"?>\n<MPD profiles="urn:mpeg:dash:profile:isoff-on-demand:2011">'
    b"<Period><BaseURL>private.wav</BaseURL></Period></MPD>\n"
)
PLAYLISTS = {
    "concat": b"ffconcat version 1.0\nfile 'private.wav'\n",
    "hls": b"#EXTM3U\n#EXTINF:5,\nprivate.wav\n",
    "dash": _DASH,
    "after-bom": b"\xef\xbb\xbf\nffconcat version 1.0\nfile 'private.wav'\n",
    "after-id3": b"ID3\x04\x00\x00\x00\x00\x00\x04abcdffconcat version 1.0\nfile 'private.wav'\n",
}


def _wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(8000)
        out.writeframes(struct.pack("<h", 1000) * 4000)
    return buf.getvalue()


class _Av:
    """Records each open; ``old`` still takes ``metadata_errors``, as PyAV did before 19."""

    def __init__(self, old: bool):
        self.old, self.opened = old, []

    def open(self, source, **kwargs):
        if "metadata_errors" in kwargs and not self.old:
            raise TypeError("open() got an unexpected keyword argument 'metadata_errors'")
        self.opened.append(kwargs)
        return "container"


@pytest.mark.parametrize("as_path", [True, False], ids = ["path", "buffer"])
@pytest.mark.parametrize("name", PLAYLISTS)
def test_a_playlist_is_refused_before_it_is_opened(name, as_path, tmp_path):
    source = io.BytesIO(PLAYLISTS[name])
    if as_path:
        source = tmp_path / "clip.wav"
        source.write_bytes(PLAYLISTS[name])
    av = _Av(old = False)
    with pytest.raises(ValueError, match = "Playlists"):
        import_fixes._audio_av_open(av, source)
    assert av.opened == []


@pytest.mark.parametrize("old", [True, False], ids = ["pyav-before-19", "pyav-19"])
def test_a_clip_opens_from_its_start_without_network_protocols(old, tmp_path):
    path = tmp_path / "clip.wav"
    path.write_bytes(_wav())
    buffer = io.BytesIO(_wav())
    av = _Av(old)
    assert import_fixes._audio_av_open(av, str(path)) == "container"
    assert import_fixes._audio_av_open(av, buffer) == "container"
    assert buffer.tell() == 0
    assert [call["container_options"] for call in av.opened] == [
        {"protocol_whitelist": "file"},
        {"protocol_whitelist": "none"},
    ]


def test_real_pyav_decodes_a_clip_and_not_the_file_a_playlist_names(tmp_path, monkeypatch):
    pytest.importorskip("av")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "private.wav").write_bytes(_wav())
    samples, rate = import_fixes._audio_decode_with_av(io.BytesIO(_wav()))
    assert rate == 8000 and len(samples) == 4000
    assert len(import_fixes._audio_decode_with_av(str(tmp_path / "private.wav"))[0]) == 4000
    with pytest.raises(ValueError, match = "Playlists"):
        import_fixes._audio_decode_with_av(io.BytesIO(PLAYLISTS["concat"]))


_RENAME = {
    "_audio_decode_with_av": "_decode_with_av",
    "_audio_av_open": "_av_open",
    "_audio_head": "_head",
    "_audio_refuse_playlist": "refuse_playlist",
    "_AUDIO_HEAD_BYTES": "_HEAD_BYTES",
    "_AUDIO_PLAYLIST_MARKS": "_PLAYLIST_MARKS",
    "ValueError": "PlaylistRefused",
}


def _normalized(path: Path, name: str, rename: dict) -> str:
    """The body without what may differ: names, annotations, docstrings and imports."""
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
    fn.name = "f"
    fn.returns = None
    for arg in fn.args.args:
        arg.annotation = None
    fn.body = [
        b
        for b in fn.body
        if not isinstance(b, (ast.Import, ast.ImportFrom))
        and not (isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant))
    ]
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and n.id in rename:
            n.id = rename[n.id]
    return ast.dump(fn)


@pytest.mark.parametrize(
    ("library", "studio", "file"),
    [
        ("_audio_decode_with_av", "_decode_with_av", "datasets/audio_decode.py"),
        ("_audio_read_mono", "_read_mono", "datasets/audio_decode.py"),
        ("_audio_av_open", "_av_open", "datasets/audio_decode.py"),
        ("_audio_head", "_head", "media_playlist.py"),
        ("_audio_refuse_playlist", "refuse_playlist", "media_playlist.py"),
    ],
)
def test_the_library_and_studio_decoders_do_not_drift(library, studio, file):
    # Studio's API process never imports unsloth, so it carries its own copy of the decoder.
    if not (_STUDIO / file).exists():
        pytest.skip("no studio checkout")
    rename = dict(_RENAME)
    if not library.endswith("refuse_playlist"):
        del rename["ValueError"]
    assert _normalized(_LIBRARY, library, rename) == _normalized(_STUDIO / file, studio, {})
