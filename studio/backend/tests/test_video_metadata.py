# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import io
import json
import os
import re
import tempfile
from pathlib import Path

import pytest

av = pytest.importorskip("av")
np = pytest.importorskip("numpy")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import core.inference.video_gallery as gallery  # noqa: E402
from auth.authentication import get_current_subject  # noqa: E402
from core.inference import video_metadata  # noqa: E402
from routes.video import router  # noqa: E402

META = {
    **{"prompt": "a sloth\nsurfing 中文", "negative_prompt": "blurry", "width": 64, "height": 48},
    **{"num_frames": 8, "fps": 8, "duration_s": 1.0, "steps": 30, "guidance": 6.0, "seed": 7},
    **{"has_audio": True, "model": "unsloth/some-video-model"},
    "created_at": "2026-12-23T00:00:00Z",
}


def tiny_clip(
    container = "mp4",
    *,
    audio = True,
    metadata = None,
    options = None,
    codec = "libx264",
) -> bytes:
    fd, path = tempfile.mkstemp()
    os.close(fd)
    with av.open(path, "w", format = container, options = options or {}) as out:
        out.metadata.update(metadata or {})
        video = out.add_stream(codec, rate = 8)
        video.width, video.height, video.pix_fmt = 64, 48, "yuv420p"
        if codec == "libx264":
            for name, value in (("color_primaries", 1), ("color_trc", 13), ("colorspace", 1)):
                setattr(video.codec_context, name, value)
        sound = out.add_stream("aac", rate = 48000, layout = "mono") if audio else None
        for i in range(8):
            picture = np.full((48, 64, 3), i * 30, dtype = np.uint8)
            out.mux(video.encode(av.VideoFrame.from_ndarray(picture, format = "rgb24")))
        out.mux(video.encode())
        if sound is not None:
            wave = av.AudioFrame.from_ndarray(
                np.zeros((1, 48000), dtype = np.float32), format = "fltp", layout = "mono"
            )
            wave.sample_rate, wave.pts = 48000, 0
            out.mux(sound.encode(wave))
            out.mux(sound.encode())
    data = Path(path).read_bytes()
    os.unlink(path)
    return data


def _packets(data: bytes) -> list:
    with av.open(io.BytesIO(data)) as clip:
        return [(p.stream.type, p.pts, p.dts, bytes(p)) for p in clip.demux() if p.size]


@pytest.fixture(autouse = True)
def _gallery(monkeypatch, tmp_path):
    monkeypatch.setattr(gallery, "gallery_dir", lambda: tmp_path)
    return tmp_path


def _saved(
    tmp_path,
    mp4,
    meta = META,
) -> bytes:
    return (tmp_path / f"{gallery.save(mp4, meta)['id']}.mp4").read_bytes()


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(router, prefix = "/api/inference")
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    return TestClient(app)


def _read(
    client,
    data,
    name = "clip.mp4",
):
    reply = client.post("/api/inference/video/read-settings", files = {"file": (name, data)})
    assert reply.status_code == 200, reply.text
    return reply.json()


@pytest.mark.parametrize("options", [None, {"movflags": "faststart"}])
def test_settings_round_trip_and_the_media_is_untouched(client, tmp_path, options):
    clip = tiny_clip(options = options)
    saved = _saved(tmp_path, clip)
    assert _read(client, saved) == {"settings": META, "source": "unsloth"}
    assert _packets(saved) == _packets(clip)
    assert (saved.index(b"moov") < saved.index(b"mdat")) is bool(options)
    with av.open(io.BytesIO(saved)) as after:
        assert len(list(after.decode(video = 0))) == 8
        colour = after.streams.video[0].codec_context
        assert (colour.color_primaries, colour.color_trc) == (1, 13)
        assert after.metadata["title"] == "a sloth surfing 中文" and "encoder" in after.metadata
    twice = _saved(tmp_path, saved, {**META, "seed": 9})
    assert _read(client, twice)["settings"]["seed"] == 9 and _packets(twice) == _packets(clip)


def test_joined_video_has_a_title_but_no_generation_settings(client, tmp_path):
    clip = tiny_clip()
    title = "Joined from 2 clips"
    meta = {**META, "prompt": title}
    joined = _saved(tmp_path, clip, {**meta, "joined_from": ["first", "second"]})
    assert _read(client, joined) == {"settings": None, "source": None}
    assert _packets(joined) == _packets(clip)
    with av.open(io.BytesIO(joined)) as after:
        assert after.metadata["title"] == title
    # The same words can also be an actual generation prompt.
    assert _read(client, _saved(tmp_path, clip, meta))["settings"] == meta


def test_saving_a_file_on_disk_leaves_it_in_place(tmp_path):
    source = tmp_path / "download.part"
    source.write_bytes(clip := tiny_clip())
    assert b"a sloth" in _saved(tmp_path, source) and source.read_bytes() == clip


def test_paths_and_connection_ids_never_leave_with_the_file(tmp_path):
    meta = {
        **META,
        "model": "/Users/someone/models/clip-model.gguf",
        "gguf_filename": "/Users/someone/models/clip-model.gguf",
        "baked_loras": ["/Users/someone/loras/style.safetensors"],
        "provider": "someone@example.com",
        "generator": "external::provider-id::model",
        "source_file": "/Users/someone/frame.png",
        "first_frame": "data:image/png;base64,AAAA",
    }
    saved = _saved(tmp_path, tiny_clip(), meta)
    for secret in (b"/Users", b"someone", b"provider-id", b"base64"):
        assert secret not in saved
    assert b"clip-model" in saved


def test_a_clip_that_cannot_carry_settings_is_saved_as_it_is(tmp_path):
    fragmented = tiny_clip(options = {"movflags": "frag_keyframe+empty_moov"})
    for data in (b"not a video", b"\x00\x00\x00\x18ftypmp42", fragmented, tiny_clip()[:-20]):
        assert _saved(tmp_path, data) == data


def _node(kind, **inputs):
    return {"class_type": kind, "inputs": inputs}


SIZE = {"width": 832, "height": 480}
CONDITIONS = {"positive": ["4", 0], "negative": ["4", 1], "latent_image": ["4", 2]}
COMFY = {
    "1": _node("UNETLoader", unet_name = "wan2.2_t2v.safetensors"),
    "2": _node("CLIPTextEncode", text = "a fox", clip = ["9", 0]),
    "3": _node("CLIPTextEncode", text = "blurry", clip = ["9", 0]),
    "4": _node("WanImageToVideo", positive = ["2", 0], negative = ["3", 0], length = 81, **SIZE),
    "5": _node("KSampler", seed = 1234, steps = 20, cfg = 3.5, model = ["1", 0], **CONDITIONS),
    "6": _node("CreateVideo", images = ["5", 0], fps = 16),
}
COMFY_SETTINGS = {
    **{"prompt": "a fox", "negative_prompt": "blurry", "num_frames": 81, "fps": 16, **SIZE},
    **{"steps": 20, "guidance": 3.5, "seed": 1234, "model": "wan2.2_t2v.safetensors"},
}


def test_a_comfyui_clip_is_read(client):
    tags = {"prompt": json.dumps(COMFY), "workflow": "{}"}
    mp4 = tiny_clip(metadata = tags, options = {"movflags": "use_metadata_tags"})
    webm = tiny_clip("webm", audio = False, metadata = tags, codec = "libvpx-vp9")
    for name, data in (("a.mp4", mp4), ("a.webm", webm)):
        assert _read(client, data, name) == {"settings": COMFY_SETTINGS, "source": "comfyui"}
    nested = tiny_clip(metadata = {"comment": json.dumps({"prompt": json.dumps(COMFY)})})
    assert _read(client, nested)["source"] == "comfyui"


@pytest.mark.parametrize(
    "inputs",
    [{"positive": ["1", 0], "model": ["1", 0]}, [], {"positive": [None], "seed": [["x"], 0]}],
)
def test_a_looping_or_odd_comfyui_graph_ends(inputs):
    graph = {"1": {"class_type": "KSampler", "inputs": inputs}}
    assert video_metadata.checked_settings(video_metadata._comfy_settings(graph)) == {}


# The Images page reads the same table: frontend/tests/workflow-texts.test.ts.
WORKFLOWS = json.loads(
    (Path(__file__).parent / "fixtures/workflow_texts.json").read_text(encoding = "utf-8")
)


@pytest.mark.parametrize("row", WORKFLOWS, ids = [row["name"] for row in WORKFLOWS])
def test_the_texts_and_loras_of_another_programs_workflow(row):
    graph = {k: {"class_type": c, "inputs": i} for k, (c, i) in row["graph"].items()}
    found = video_metadata._comfy_settings(graph)
    assert (found["prompt"] or "", found["negative_prompt"]) == (row["prompt"], row["negative"])
    assert found["guidance"] == row.get("guidance", found["guidance"])
    assert [re.sub(r"^(LoRA \S+) \(.*", r"\1", note) for note in found["notes"]] == row["notes"]


def test_what_does_not_come_over_is_told_beside_the_settings(client):
    lora = {"lora_name": "style.safetensors", "strength_model": 0.5, "model": ["1", 0]}
    graph = {
        **COMFY,
        "2": _node("CLIPTextEncode", text = ["8", 0], clip = ["9", 0]),
        "5": _node("KSampler", seed = 1234, steps = 20, cfg = 3.5, model = ["7", 0], **CONDITIONS),
        "7": _node("LoraLoaderModelOnly", **lora),
        "8": _node("TextGenerate", prompt = "expand: a fox", max_length = 512),
    }
    told = _read(client, tiny_clip(metadata = {"comment": json.dumps({"prompt": graph})}))
    assert told["settings"] == {k: v for k, v in COMFY_SETTINGS.items() if k != "prompt"}
    assert told["notes"] == [
        "prompt (no text could be read, the text in the box is kept)",
        "LoRA style.safetensors (strength 0.5, add it by hand)",
    ]


@pytest.mark.parametrize("switched", [False, True])
def test_one_output_with_both_texts(switched):
    graph = {
        "1": _node("WanVideoTextEncode", positive_prompt = "a fox", negative_prompt = "blurry"),
        "2": _node("WanVideoSampler", text_embeds = ["1", 0], model = ["3", 0], cfg = 6),
        "3": _node("WanVideoModelLoader", model = "wan.safetensors", lora = ["4", 0]),
        "4": _node("WanVideoLoraSelect", lora = "style.safetensors", prev_lora = ["5", 0]),
        "5": _node("WanVideoLoraSelect", lora = "fast.safetensors"),
    }
    if switched:
        graph["6"] = _node("ComfySwitchNode", switch = True, on_true = ["1", 0], on_false = ["7", 0])
        graph["2"]["inputs"]["text_embeds"] = ["6", 0]
    found = video_metadata._comfy_settings(graph)
    assert [found[k] for k in ("prompt", "negative_prompt", "model")] == [
        *("a fox", "blurry", "wan.safetensors")
    ]
    assert {note.split()[1] for note in found["notes"]} == {
        *("style.safetensors", "fast.safetensors")
    }


def test_what_studio_has_no_setting_for_is_named():
    row = next(row for row in WORKFLOWS if "guidance" in row)
    graph = {k: _node(c, **i) for k, (c, i) in row["graph"].items()}
    guider = next(n["inputs"] for n in graph.values() if "audio_cfg" in n["inputs"])
    guider.update(audio_cfg = 7, positive = ["30", 0], negative = ["30", 1])
    sides = {"positive": ["17", 0], "negative": ["17", 1], "control_net": ["31", 0]}
    graph["30"] = _node("ControlNetApplyAdvanced", strength = 1, **sides)
    graph["31"] = _node("ControlNetLoader", control_net_name = "depth.safetensors")
    found = video_metadata._comfy_settings(graph)
    assert (found["prompt"], found["guidance"]) == (row["prompt"], row["guidance"])
    assert found["notes"] == [
        "audio guidance 7 (there is no setting for it)",
        "ControlNet depth.safetensors (not available for video)",
    ]


def test_the_notes_of_a_strangers_clip_stay_short():
    loras = {f"lora_{i}": {"on": True, "lora": f"{i}{'x' * 5000}.pt"} for i in range(1000)}
    twice = {"string_a": ["8", 0], "string_b": ["8", 0], "delimiter": ["8", 0]}
    graph = {
        "1": _node("KSampler", seed = 1, model = ["2", 0], positive = ["3", 0]),
        "2": _node("Power Lora Loader", **loras),
        "3": _node("CLIPTextEncode", text = ["4", 0]),
        **{
            str(i): _node("StringConcatenate", **{**twice, "string_a": [str(i + 1), 0]})
            for i in (4, 5)
        },
        "6": _node("PrimitiveString", value = "x" * 90_000),
        "8": _node("PrimitiveString", value = "x" * 90_000),
    }
    notes = video_metadata._comfy_settings(graph)["notes"]
    assert notes[0].startswith("prompt (no text could be read") and notes[-1].startswith("984 more")
    assert len(notes) == 18 and max(map(len, notes)) < 160


def test_every_field_is_checked_on_the_way_in(client):
    given = {
        "prompt": "ok",
        "seed": -1,
        "steps": "30",
        "guidance": 1e9,
        "width": True,
        "fps": 24.5,
        "baked_loras": ["a", 3, ""],
        "connection_options": {"resolution": "720p", "x": {"y": 1}},
        "id": "../../etc",
        "url": "https://example.com",
    }
    clip = tiny_clip(metadata = {"comment": json.dumps({"unsloth": given})})
    assert _read(client, clip)["settings"] == {
        "prompt": "ok",
        "baked_loras": ["a"],
        "connection_options": {"resolution": "720p"},
    }


def test_a_file_without_readable_settings_answers_null(client):
    clip = tiny_clip()
    deep = tiny_clip(metadata = {"comment": '{"unsloth":' + "[" * 5000})
    junk = (b"", b"junk" * 100, b"\x00\x00\x00\x18ftypmp42" + b"\xff" * 200)
    for data in (*junk, clip, clip[: len(clip) // 2], deep):
        assert _read(client, data) == {"settings": None, "source": None}


def test_half_an_emoji_in_a_strangers_clip_is_left_out(client):
    clip = tiny_clip(
        audio = False,
        metadata = {
            "comment": '{"unsloth": {"prompt": "\\ud83d cat", "steps": 4, "baked_loras": ["\\ud83d", "a"], "connection_options": {"\\ud83d": "x", "y": "z"}}}'
        },
    )
    assert _read(client, clip)["settings"] == {
        "steps": 4,
        "baked_loras": ["a"],
        "connection_options": {"y": "z"},
    }
