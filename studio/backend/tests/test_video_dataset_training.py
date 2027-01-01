# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A video column must reach the vision collator, not train as text with the clip dropped."""

import pytest
from datasets import Dataset

from hub.utils.dataset_format import check_dataset_format
from utils.datasets import format_and_template_dataset

QUESTION = "What colour is the ball and which way does it move?"
ANSWERS = ["red moves left", "blue moves right"]
CLIPS = ["clips/clip00.mp4", "clips/clip01.mp4"]


def _messages_rows():
    return Dataset.from_list(
        [
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "video", "video": clip},
                            {"type": "text", "text": QUESTION},
                        ],
                    },
                    {"role": "assistant", "content": [{"type": "text", "text": answer}]},
                ]
            }
            for clip, answer in zip(CLIPS, ANSWERS)
        ]
    )


def _flat_rows():
    return Dataset.from_dict({"video": CLIPS, "question": [QUESTION] * 2, "answer": ANSWERS})


def _format(ds):
    info = format_and_template_dataset(
        ds,
        model_name = "unsloth/Qwen2.5-VL-3B-Instruct",
        tokenizer = None,
        is_vlm = True,
        dataset_name = "local",
    )
    assert info["success"], info["errors"]
    assert info["final_format"] == "vlm_messages"
    return list(info["dataset"])


def _video_parts(row):
    return [
        part
        for message in row["messages"]
        for part in message["content"]
        if part.get("type") == "video"
    ]


@pytest.mark.parametrize("rows", [_messages_rows, _flat_rows], ids = ["messages", "flat"])
def test_check_format_routes_video_to_the_vision_path(rows):
    result = check_dataset_format(rows(), is_vlm = True)
    # is_image is what the UI sends back as is_dataset_image, which selects the VLM trainer.
    assert result["is_image"] is True
    assert result["requires_manual_mapping"] is False
    assert result["detected_format"] in ("vlm_messages", "video_text")


def test_messages_rows_keep_their_video_parts():
    out = _format(_messages_rows())
    assert [_video_parts(row) for row in out] == [
        [{"type": "video", "video": clip}] for clip in CLIPS
    ]


def test_flat_video_rows_become_video_messages():
    out = _format(_flat_rows())
    for row, clip, answer in zip(out, CLIPS, ANSWERS):
        user, assistant = row["messages"]
        assert user["content"] == [
            {"type": "video", "video": clip},
            {"type": "text", "text": QUESTION},
        ]
        assert assistant["content"] == [{"type": "text", "text": answer}]


@pytest.mark.parametrize(
    "clip", ["clips/a.webm", {"bytes": None, "path": "clips/a.webm"}], ids = ["str", "dict"]
)
def test_webm_in_a_video_column_is_video_not_audio(clip):
    ds = Dataset.from_list([{"video": clip, "answer": "red moves left"}] * 2)
    result = check_dataset_format(ds, is_vlm = True)
    assert result["is_image"] is True
    assert result["is_audio"] is False
    assert result["detected_format"] == "video_text"


def test_audio_in_a_column_named_video_stays_audio():
    ds = Dataset.from_list([{"video": {"bytes": None, "path": "a.wav"}, "text": "hello"}] * 2)
    result = check_dataset_format(ds, is_vlm = True)
    assert result["is_audio"] is True
    assert "video" not in (result["multimodal_columns"] or [])


def test_text_columns_named_like_video_stay_text():
    ds = Dataset.from_dict(
        {"video_id": ["abc", "def"], "video title": ["Cooking", "Hiking"], "text": ["a", "b"]}
    )
    result = check_dataset_format(ds, is_vlm = True)
    assert result["is_image"] is False


def _mlx_adapter():
    # worker.py pulls the whole CUDA/MLX import chain; the adapter itself is self-contained.
    import ast
    import gc
    from pathlib import Path

    source = (Path(__file__).parents[1] / "core" / "training" / "worker.py").read_text(
        encoding = "utf-8"
    )
    nodes = [
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("_adapt_for_mlx_vlm", "_own_mlx_video_values")
    ]
    namespace = {
        "gc": gc,
        "_resize_mlx_vlm_image": lambda image, *a, **k: image,
        "_resize_mlx_vlm_images": lambda images, *a, **k: images,
    }
    exec(compile(ast.Module(nodes, []), "worker.py", "exec"), namespace)

    def adapt(items, **options):
        """With and without fit: the same rows, or the same error at the same row."""
        results, error = [], None
        for fit in (None, lambda read: read()):
            rows = list(items) if type(items) is list else items
            try:
                results.append(namespace["_adapt_for_mlx_vlm"](rows, fit = fit, **options))
            except Exception as raised:
                error = raised
                results.append((type(raised), str(raised)))
        assert results[0] == results[1]
        if error is not None:
            raise error
        return results[0]

    return adapt


def test_mlx_adapter_keeps_video_instead_of_dropping_it():
    out = _mlx_adapter()(_format(_messages_rows()))
    for row, clip in zip(out, CLIPS):
        assert row["videos"] == clip
        assert [
            part
            for message in row["messages"]
            for part in message["content"]
            if part.get("type") == "video"
        ] == [{"type": "video"}]


def test_mlx_adapter_reads_a_top_level_video_column():
    out = _mlx_adapter()(_format(_flat_rows()))
    for row, clip in zip(out, CLIPS):
        assert row["videos"] == clip


def test_mlx_adapter_hoists_a_row_image_as_images_beside_a_video():
    row = {
        "messages": [
            {"role": "user", "content": [{"type": "image"}, {"type": "video", "video": CLIPS[0]}]}
        ],
        "image": "img.png",
    }
    out = _mlx_adapter()(
        [row, {**row, "messages": [{"role": "user", "content": [{"type": "image"}]}]}]
    )
    assert out[0]["images"] == "img.png" and "image" not in out[0]
    assert out[1]["image"] == "img.png" and "images" not in out[1]


def test_mlx_adapter_keeps_decode_hints_on_the_placeholder():
    rows = _messages_rows().to_list()
    rows[0]["messages"][0]["content"][0].update(fps = 4.0, nframes = 12)
    out = _mlx_adapter()(_format(Dataset.from_list(rows)))
    assert out[0]["videos"] == CLIPS[0]
    assert {"type": "video", "fps": 4.0, "nframes": 12} in out[0]["messages"][0]["content"]


def test_mlx_adapter_skips_rows_whose_video_column_is_null():
    def row(parts, clips):
        return {
            "messages": [
                {"role": "user", "content": parts + [{"type": "text", "text": QUESTION}]},
                {"role": "assistant", "content": [{"type": "text", "text": ANSWERS[0]}]},
            ],
            "videos": clips,
        }

    ds = Dataset.from_list([row([{"type": "video"}], [CLIPS[0]]), row([], None)])
    out = _mlx_adapter()(_format(ds))
    assert out[0]["videos"] == [CLIPS[0]]
    assert "videos" not in out[1]


@pytest.mark.parametrize("url", ["https://example.com/clip.mp4", "HTTP://example.com/clip.mov?x=1"])
@pytest.mark.parametrize("shape", ["flat", "messages"])
def test_remote_video_urls_are_refused_with_a_clear_message(url, shape):
    # Never handed to the collator to fetch unguarded, nor read as a local path for a managed account.
    if shape == "flat":
        ds = Dataset.from_dict({"video": [url] * 2, "answer": ANSWERS})
    else:
        ds = Dataset.from_list(
            [
                {
                    "messages": [
                        {"role": "user", "content": [{"type": "video", "video": url}]},
                        {"role": "assistant", "content": [{"type": "text", "text": a}]},
                    ]
                }
                for a in ANSWERS
            ]
        )
    info = format_and_template_dataset(
        ds,
        model_name = "unsloth/Qwen2.5-VL-3B-Instruct",
        tokenizer = None,
        is_vlm = True,
        dataset_name = "local",
    )
    assert not info["success"]
    assert "Remote video URLs are not fetched" in " ".join(map(str, info["errors"]))


def test_completion_is_a_video_answer_column():
    ds = Dataset.from_dict({"video": CLIPS, "completion": ANSWERS})
    assert check_dataset_format(ds, is_vlm = True)["detected_format"] == "video_text"
    for row, answer in zip(_format(ds), ANSWERS):
        assert row["messages"][1]["content"] == [{"type": "text", "text": answer}]


def test_a_video_column_with_no_answer_column_is_not_reported_as_formatted():
    ds = Dataset.from_dict({"video": CLIPS, "notes_id": ["1", "2"]})
    info = format_and_template_dataset(
        ds,
        model_name = "unsloth/Qwen2.5-VL-3B-Instruct",
        tokenizer = None,
        is_vlm = True,
        dataset_name = "local",
    )
    assert not info["success"]
    assert info["requires_manual_mapping"] is True
    assert "video" in " ".join(map(str, info["errors"]))


def test_a_null_first_video_row_still_reads_as_video():
    ds = Dataset.from_dict({"video": [None, *CLIPS], "answer": [None, *ANSWERS]})
    result = check_dataset_format(ds, is_vlm = True)
    assert result["is_image"] is True
    assert result["detected_format"] == "video_text"
    out = _format(ds)
    assert [_video_parts(row) for row in out] == [[{"type": "video", "video": c}] for c in CLIPS]


def test_a_blank_first_answer_still_finds_the_answer_column():
    ds = Dataset.from_dict({"video": CLIPS, "answer": ["  ", ANSWERS[1]]})
    assert check_dataset_format(ds, is_vlm = True)["detected_format"] == "video_text"
    out = _format(ds)
    assert len(out) == 1 and out[0]["messages"][1]["content"] == [
        {"type": "text", "text": ANSWERS[1]}
    ]


def test_every_video_column_reaches_the_message():
    ds = Dataset.from_dict(
        {"video_front": CLIPS, "video_side": ["clips/side0.mp4", None], "answer": ANSWERS}
    )
    out = _format(ds)
    assert _video_parts(out[0]) == [
        {"type": "video", "video": CLIPS[0]},
        {"type": "video", "video": "clips/side0.mp4"},
    ]
    assert _video_parts(out[1]) == [{"type": "video", "video": CLIPS[1]}]


class _DecodedVideo:
    """What a datasets `Video` feature yields with decoding on: a decoder carrying its source."""

    def __init__(self, path):
        self._hf_encoded = {"path": path, "bytes": None}


def test_decoded_hf_video_cells_are_video():
    from utils.datasets.format_conversion import convert_video_to_vlm_format
    from utils.datasets.format_detection import detect_video_structure

    rows = [{"clip": _DecodedVideo(c), "answer": a} for c, a in zip(CLIPS, ANSWERS)]
    structure = detect_video_structure(rows[0])
    assert structure["format"] == "video_text" and structure["video_column"] == "clip"
    out = convert_video_to_vlm_format(
        rows, "clip", "answer", video_columns = structure["video_columns"]
    )
    assert [_video_parts(row) for row in out] == [[{"type": "video", "video": c}] for c in CLIPS]


def test_a_numeric_answer_column_is_an_answer():
    ds = Dataset.from_dict({"video": CLIPS, "label": [0, 1]})
    assert check_dataset_format(ds, is_vlm = True)["detected_format"] == "video_text"
    out = _format(ds)
    assert [row["messages"][1]["content"][0]["text"] for row in out] == ["0", "1"]


def test_rows_mixing_video_and_image_columns_are_refused():
    from PIL import Image

    image = Image.new("RGB", (4, 4))
    ds = Dataset.from_dict({"video": CLIPS, "image": [image, image], "answer": ANSWERS})
    info = format_and_template_dataset(
        ds,
        model_name = "unsloth/Qwen2.5-VL-3B-Instruct",
        tokenizer = None,
        is_vlm = True,
        dataset_name = "local",
    )
    assert not info["success"]
    assert "image" in " ".join(map(str, info["errors"]))


def test_a_text_column_named_image_is_not_an_image():
    ds = Dataset.from_dict({"video": CLIPS, "image_caption": ["a", "b"], "answer": ANSWERS})
    assert len(_format(ds)) == 2


def test_byte_backed_hf_video_is_refused_with_a_clear_message():
    from utils.datasets.format_conversion import convert_video_to_vlm_format
    from utils.datasets.format_detection import detect_video_structure

    clip = _DecodedVideo(None)
    clip._hf_encoded["bytes"] = b"\x00\x00\x00\x18ftypmp42"
    row = {"clip": clip, "answer": "red"}
    structure = detect_video_structure(row)
    assert structure["video_column"] == "clip"
    with pytest.raises(ValueError, match = "embedded bytes"):
        convert_video_to_vlm_format([row], "clip", "answer")


def test_a_blank_optional_clip_is_skipped_not_fatal():
    from utils.datasets.format_conversion import convert_video_to_vlm_format

    rows = [{"front": CLIPS[0], "side": "  ", "answer": "red"}]
    out = convert_video_to_vlm_format(rows, "front", "answer", video_columns = ["front", "side"])
    assert _video_parts(out[0]) == [{"type": "video", "video": CLIPS[0]}]


def test_embedded_bytes_with_a_filename_only_path_are_refused():
    from utils.datasets.format_conversion import convert_video_to_vlm_format

    clip = _DecodedVideo("clip.mp4")
    clip._hf_encoded["bytes"] = b"\x00\x00\x00\x18ftypmp42"
    with pytest.raises(ValueError, match = "embedded bytes"):
        convert_video_to_vlm_format([{"clip": clip, "answer": "red"}], "clip", "answer")


def test_cached_hub_clips_resolve_when_the_repo_cannot_be_listed(monkeypatch, tmp_path):
    import huggingface_hub

    from utils.datasets.format_conversion import convert_video_to_vlm_format

    class Api:
        def list_repo_files(self, *a, **kw):
            raise OSError("offline")

    def download(
        repo_id,
        filename,
        local_files_only = False,
        **kw,
    ):
        assert local_files_only
        return str(tmp_path / filename)

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    rows = [{"video": "videos/clip00.mp4", "answer": "red"}]
    out = convert_video_to_vlm_format(rows, "video", "answer", dataset_name = "someone/clips")
    assert _video_parts(out[0])[0]["video"] == str(tmp_path / "videos/clip00.mp4")


def test_an_image_past_the_detection_probe_is_still_refused():
    from PIL import Image

    from utils.datasets.format_conversion import convert_video_to_vlm_format

    rows = [{"video": CLIPS[0], "image": None, "answer": "a"}] * 40
    rows = rows + [{"video": CLIPS[1], "image": Image.new("RGB", (4, 4)), "answer": "b"}]
    with pytest.raises(ValueError, match = "image"):
        convert_video_to_vlm_format(rows, "video", "answer")


def test_hub_relative_clips_resolve_from_the_dataset_repo(monkeypatch, tmp_path):
    import huggingface_hub

    from utils.datasets.format_conversion import convert_video_to_vlm_format, own_message_videos

    calls, revisions = [], []

    class Api:
        def list_repo_files(
            self,
            repo_id,
            repo_type = None,
            revision = None,
        ):
            assert (repo_id, repo_type) == ("someone/clips", "dataset")
            revisions.append(("list", revision))
            return ["videos/clip00.mp4", "videos/clip01.mp4", "README.md"]

    def download(
        repo_id,
        filename,
        repo_type = None,
        revision = None,
        cache_dir = None,
        **kw,
    ):
        calls.append(filename)
        revisions.append(("download", revision))
        return str(tmp_path / filename)

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    rows = [{"video": f"videos/clip0{i}.mp4", "answer": a} for i, a in enumerate(ANSWERS)]
    out = convert_video_to_vlm_format(rows, "video", "answer", dataset_name = "someone/clips")
    assert [_video_parts(r)[0]["video"] for r in out] == [
        str(tmp_path / f"videos/clip0{i}.mp4") for i in range(2)
    ]
    assert {revision for _, revision in revisions} == {None}
    messages = [
        {"messages": [{"role": "user", "content": [{"type": "video", "video": "clip01.mp4"}]}]}
    ]
    out = own_message_videos(messages, dataset_name = "someone/clips")
    assert _video_parts(out[0])[0]["video"] == str(tmp_path / "videos/clip01.mp4")

    # A pinned dataset revision lists and downloads clips from that revision, not main.
    revisions.clear()
    convert_video_to_vlm_format(
        rows, "video", "answer", dataset_name = "someone/clips", dataset_revision = "abc123"
    )
    own_message_videos(messages, dataset_name = "someone/clips", dataset_revision = "abc123")
    assert revisions and {revision for _, revision in revisions} == {"abc123"}

    adapt = _mlx_adapter()
    bare = {
        "messages": [{"role": "user", "content": [{"type": "video"}]}],
        "videos": ["clip00.mp4"],
    }
    from utils.datasets.format_conversion import _HubClips

    out = adapt([bare], hub = _HubClips("someone/clips"))
    assert out[0]["videos"] == [str(tmp_path / "videos/clip00.mp4")]


def test_the_dataset_revision_reaches_the_clip_resolver_from_every_trainer():
    import ast
    from pathlib import Path

    backend = Path(__file__).parents[1]
    for path in ("core/training/trainer.py", "core/training/worker.py"):
        tree = ast.parse((backend / path).read_text(encoding = "utf-8"))
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and getattr(node.func, "id", None) == "format_and_template_dataset"
            # Clips are resolved only on the VLM path; a text-only call never reaches them.
            and any(
                kw.arg == "is_vlm"
                and not (isinstance(kw.value, ast.Constant) and kw.value.value is False)
                for kw in node.keywords
            )
        ]
        assert calls, path
        missing = [
            c.lineno for c in calls if not any(kw.arg == "dataset_revision" for kw in c.keywords)
        ]
        assert (
            not missing
        ), f"{path}: format_and_template_dataset without dataset_revision at {missing}"


def test_a_lone_column_of_clip_paths_is_not_raw_text():
    from utils.datasets.format_detection import is_plain_text_dataset
    assert not is_plain_text_dataset(Dataset.from_dict({"clip": CLIPS}))
    assert is_plain_text_dataset(Dataset.from_dict({"text": ["a story", "another"]}))


def test_an_ambiguous_bare_clip_name_is_refused(monkeypatch, tmp_path):
    import huggingface_hub

    from utils.datasets.format_conversion import convert_video_to_vlm_format

    class Api:
        def list_repo_files(
            self,
            repo_id,
            repo_type = None,
            revision = None,
        ):
            return ["train/clip.mp4", "test/clip.mp4"]

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **k: str(tmp_path / "x.mp4"))
    with pytest.raises(ValueError, match = "train/clip.mp4"):
        convert_video_to_vlm_format(
            [{"video": "clip.mp4", "answer": "a"}], "video", "answer", dataset_name = "someone/clips"
        )
    out = convert_video_to_vlm_format(
        [{"video": "test/clip.mp4", "answer": "a"}], "video", "answer", dataset_name = "someone/clips"
    )
    assert _video_parts(out[0])[0]["video"] == str(tmp_path / "x.mp4")


@pytest.mark.parametrize("repo_files", [["clip.mp4", "sub/clip.mp4"], ["sub/clip.mp4", "clip.mp4"]])
def test_a_root_level_clip_is_its_own_repo_path(monkeypatch, tmp_path, repo_files):
    import huggingface_hub

    from utils.datasets.format_conversion import convert_video_to_vlm_format

    class Api:
        def list_repo_files(
            self,
            repo_id,
            repo_type = None,
            revision = None,
        ):
            return repo_files

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda repo, filename, **k: str(tmp_path / filename)
    )
    # "clip.mp4" is the root file's repo-relative path, so it is exact whatever the listing order.
    for name in ("clip.mp4", "sub/clip.mp4"):
        out = convert_video_to_vlm_format(
            [{"video": name, "answer": "a"}], "video", "answer", dataset_name = "someone/clips"
        )
        assert _video_parts(out[0])[0]["video"] == str(tmp_path / name)


def test_a_classlabel_answer_trains_on_the_class_name():
    from datasets import ClassLabel, Features, Value

    features = Features({"video": Value("string"), "label": ClassLabel(names = ["cat", "dog"])})
    ds = Dataset.from_dict({"video": CLIPS, "label": [1, 0]}, features = features)
    out = _format(ds)
    assert [row["messages"][1]["content"][0]["text"] for row in out] == ["dog", "cat"]


def test_rows_without_a_class_or_a_number_are_left_out():
    """-1 marks a missing class and stopped the conversion; a missing number trained the word nan."""
    from datasets import ClassLabel, Features, Value

    from utils.datasets.format_conversion import convert_video_to_vlm_format

    videos = [*CLIPS, CLIPS[0]]
    classes = Features({"video": Value("string"), "label": ClassLabel(names = ["cat", "dog"])})
    for ds, want in (
        (
            Dataset.from_dict({"video": videos, "label": [1, -1, 0]}, features = classes),
            ["dog", "cat"],
        ),
        (Dataset.from_dict({"video": videos, "label": [0.5, float("nan"), 2.0]}), ["0.5", "2.0"]),
    ):
        out = convert_video_to_vlm_format(ds, "video", "label")
        assert [row["messages"][1]["content"][0]["text"] for row in out] == want


def test_a_manual_video_mapping_uses_the_video_converter():
    ds = Dataset.from_dict({"video": CLIPS, "ask": [QUESTION] * 2, "target": ANSWERS})
    info = format_and_template_dataset(
        ds,
        model_name = "unsloth/Qwen2.5-VL-3B-Instruct",
        tokenizer = None,
        is_vlm = True,
        dataset_name = "local",
        custom_format_mapping = {"video": "image", "target": "assistant", "ask": "user"},
    )
    assert info["success"], info["errors"]
    for row, clip, answer in zip(info["dataset"], CLIPS, ANSWERS):
        user, assistant = row["messages"]
        assert user["content"] == [
            {"type": "video", "video": clip},
            {"type": "text", "text": QUESTION},
        ]
        assert assistant["content"] == [{"type": "text", "text": answer}]


def test_a_ui_video_mapping_keeps_the_detected_question():
    ds = Dataset.from_dict({"video": CLIPS, "question": [QUESTION] * 2, "target": ANSWERS})
    info = format_and_template_dataset(
        ds,
        model_name = "unsloth/Qwen2.5-VL-3B-Instruct",
        tokenizer = None,
        is_vlm = True,
        dataset_name = "local",
        custom_format_mapping = {"video": "image", "target": "text"},
    )
    assert info["success"], info["errors"]
    for row in info["dataset"]:
        assert row["messages"][0]["content"][-1] == {"type": "text", "text": QUESTION}


def test_a_clip_with_a_spaced_name_keeps_its_question():
    clips = ["my holiday.mp4", "training clips/a.mp4"]
    ds = Dataset.from_dict({"clip": clips, "question": [QUESTION] * 2, "answer": ANSWERS})
    for row, clip in zip(_format(ds), clips):
        assert row["messages"][0]["content"] == [
            {"type": "video", "video": clip},
            {"type": "text", "text": QUESTION},
        ]


class AudioDecoder:
    def __init__(self, path):
        self._hf_encoded = {"path": path, "bytes": None}


@pytest.mark.parametrize("path", ["a.wav", "a.mp4"])
def test_decoded_hf_audio_cells_are_not_video(path):
    from utils.datasets.format_detection import detect_video_columns
    assert detect_video_columns({"audio": AudioDecoder(path), "text": "hi"}) == []


def test_an_input_column_is_the_video_question():
    ds = Dataset.from_dict({"video": CLIPS, "input": [QUESTION] * 2, "output": ANSWERS})
    for row in _format(ds):
        assert row["messages"][0]["content"][-1] == {"type": "text", "text": QUESTION}


def test_text_only_message_rows_lose_the_arrow_video_key():
    text_row = {
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "yo"}]},
        ]
    }
    ds = Dataset.from_list([_messages_rows()[0], text_row])
    for row in _format(ds):
        for message in row["messages"]:
            for part in message["content"]:
                assert None not in part.values(), part


def test_a_text_only_first_message_row_still_finds_later_video():
    text_row = {
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "yo"}]},
        ]
    }
    ds = Dataset.from_list([text_row, _messages_rows()[0]])
    result = check_dataset_format(ds, is_vlm = True)
    assert result["is_image"] is True
    assert not result["requires_manual_mapping"]


def test_a_decoded_audio_dict_with_an_mp4_path_is_not_video():
    from utils.datasets.format_detection import detect_video_columns
    cell = {"path": "clip.mp4", "array": [0.0], "sampling_rate": 16000}
    assert detect_video_columns({"audio": cell, "text": "hi"}) == []


def _mlx_video_guards(zoo_has_video):
    import ast
    from pathlib import Path

    source = (Path(__file__).parents[1] / "core" / "training" / "worker.py").read_text(
        encoding = "utf-8"
    )
    tree = ast.parse(source)
    nodes = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name in ("_mlx_video_preflight", "_require_mlx_video_collation")
        or isinstance(n, ast.Assign)
        and ast.unparse(n.targets[0]) == "_MLX_ZOO_VIDEO_TOO_OLD"
    ]
    namespace = {"_mlx_zoo_collates_video": lambda: zoo_has_video}
    exec(compile(ast.Module(nodes, []), "worker.py", "exec"), namespace)
    return namespace["_mlx_video_preflight"], namespace["_require_mlx_video_collation"]


def test_mlx_video_preflight_refuses_only_an_old_zoo():
    preflight, _ = _mlx_video_guards(zoo_has_video = True)
    preflight(_flat_rows())
    old_zoo, _ = _mlx_video_guards(zoo_has_video = False)
    with pytest.raises(ValueError, match = "newer unsloth-zoo"):
        old_zoo(_flat_rows())
    old_zoo(Dataset.from_dict({"text": ["a", "b"]}))


def test_mlx_adapter_checks_inline_clips_the_formatter_never_saw():
    row = {
        "messages": [
            {"role": "user", "content": [{"type": "video", "video": "https://example.com/c.mp4"}]}
        ]
    }
    with pytest.raises(ValueError, match = "Remote video URLs"):
        _mlx_adapter()([row])


def test_mlx_adapter_refuses_a_clip_of_another_account_in_any_row(tmp_path, monkeypatch):
    from pathlib import Path

    from utils.account_context import AccountContext, run_as
    from utils.paths import workspace_root

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "home"))
    account = AccountContext("alice-video-account", "alice")
    own = Path(run_as(account, workspace_root)) / "own.mp4"
    foreign = tmp_path / "foreign.mp4"
    for clip in (own, foreign):
        clip.parent.mkdir(parents = True, exist_ok = True)
        clip.write_bytes(b"clip")

    def row(clip):
        return {
            "messages": [{"role": "user", "content": [{"type": "video", "video": str(clip)}]}],
        }

    def adapt(*clips):
        return run_as(account, _mlx_adapter(), [row(clip) for clip in clips])

    assert [out["videos"] for out in adapt(own, own)] == [str(own)] * 2
    with pytest.raises(Exception, match = "foreign.mp4|workspace"):
        adapt(own, own, foreign)


def test_mlx_old_zoo_refuses_clips_in_any_forwarded_split():
    _, require = _mlx_video_guards(zoo_has_video = False)
    images_only = [{"messages": [], "images": "img.png"}]
    require(images_only, None)
    with pytest.raises(ValueError, match = "newer unsloth-zoo"):
        require(images_only, [{"messages": [], "videos": [CLIPS[0]]}])
    require(images_only, [{"messages": [], "images": "img.png", "videos": []}])
    _, new_zoo = _mlx_video_guards(zoo_has_video = True)
    new_zoo(images_only, [{"messages": [], "videos": [CLIPS[0]]}])


def test_mlx_training_runs_both_video_guards_around_formatting():
    import ast
    from pathlib import Path

    source = (Path(__file__).parents[1] / "core" / "training" / "worker.py").read_text(
        encoding = "utf-8"
    )
    run = next(
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == "_run_mlx_training"
    )
    lines = {}
    for node in ast.walk(run):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            lines.setdefault(node.func.id, []).append(node.lineno)
    assert len(lines["_mlx_video_preflight"]) == 1
    guard = next(
        n
        for n in ast.walk(run)
        if isinstance(n, ast.If)
        and any(
            isinstance(c, ast.Call) and getattr(c.func, "id", None) == "_mlx_video_preflight"
            for c in ast.walk(n)
        )
    )
    # Audio runs are VLM runs too, but their rows never carry clips.
    assert ast.unparse(guard.test) == "is_vlm and (not is_dataset_audio)"
    assert len(lines["_require_mlx_video_collation"]) == 1
    assert lines["_mlx_video_preflight"][0] < min(lines["format_and_template_dataset"])
    assert lines["_require_mlx_video_collation"][0] > max(lines["_adapt_for_mlx_vlm"])


@pytest.mark.parametrize("name", ["user_prompt", "problem", "inputs"])
def test_vlm_question_aliases_are_video_questions(name):
    ds = Dataset.from_dict({"video": CLIPS, name: [QUESTION] * 2, "answer": ANSWERS})
    for row in _format(ds):
        assert row["messages"][0]["content"][-1] == {"type": "text", "text": QUESTION}


@pytest.mark.parametrize("embedded", [False, True])
def test_network_share_clips_are_refused_before_any_stat(monkeypatch, embedded):
    import os

    import utils.datasets.format_conversion as fc

    stats = []
    monkeypatch.setattr(fc, "is_network_share", lambda p: p.startswith("\\\\"))
    monkeypatch.setattr(fc, "private_sources_allowed", lambda: False)
    monkeypatch.setattr(os.path, "exists", lambda p: stats.append(p) or False)
    monkeypatch.setattr(os.path, "isfile", lambda p: stats.append(p) or False)
    clip = "\\\\host\\share\\clip.mp4"
    cell = {"path": clip, "bytes": b"x"} if embedded else clip
    with pytest.raises(OSError, match = "network share"):
        fc._own_video_part(cell, None, fc._HubClips("someone/clips"))
    assert clip not in stats


@pytest.mark.parametrize("answer", ["answer", "caption"])
def test_an_empty_question_asks_for_a_caption_only_if_the_text_is_one(answer):
    rows = {"video": CLIPS, "question": [QUESTION, ""], answer: ANSWERS}
    texts = [
        next(part["text"] for part in row["messages"][0]["content"] if part["type"] == "text")
        for row in _format(Dataset.from_dict(rows))
    ]
    picked = "Answer the question in this video." if answer == "answer" else "Describe this video."
    assert texts == [QUESTION, picked]
