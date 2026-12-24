# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import base64
import importlib
import importlib.machinery
import io
import json
import json as _json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

_STUBBED = {}

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)


def _just_urls(decoded) -> list:
    return [url for url, _image in decoded]


# inference.py imports unsloth and trl at module scope, which backend CI does not install.
def _stub_if_missing(
    name,
    attrs = (),
    named_spec = False,
):
    if name in sys.modules:
        return
    try:
        importlib.import_module(name)
        return
    except Exception:  # noqa: BLE001
        pass
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, None) if named_spec else None
    module.__version__ = "0.0.0"
    module.__getattr__ = lambda _attr: MagicMock()
    for attr in attrs:
        setattr(module, attr, MagicMock())
    sys.modules[name] = module
    _STUBBED[name] = module
    parent, _, child = name.rpartition(".")
    if parent and parent in sys.modules:
        setattr(sys.modules[parent], child, module)


@pytest.fixture(scope = "module", autouse = True)
def _optional_inference_dependencies():
    try:
        for _torchao in (
            "torchao",
            "torchao.prototype",
            "torchao.prototype.safetensors",
            "torchao.prototype.safetensors.safetensors_support",
            "torchao.prototype.safetensors.safetensors_utils",
            "torchao.quantization",
            "torchao.dtypes",
            "torchao.float8",
            "torchao.utils",
        ):
            _stub_if_missing(_torchao, named_spec = True)

        _stub_if_missing(
            "unsloth", ("FastLanguageModel", "FastVisionModel", "is_bfloat16_supported")
        )
        _stub_if_missing("unsloth.chat_templates", ("get_chat_template",))
        _stub_if_missing("unsloth_zoo")
        _stub_if_missing("trl", ("SFTTrainer", "SFTConfig"))
        yield
    finally:
        for name, module in reversed(list(_STUBBED.items())):
            if sys.modules.get(name) is module:
                sys.modules.pop(name)
            parent, _, child = name.rpartition(".")
            if parent in sys.modules and vars(sys.modules[parent]).get(child) is module:
                delattr(sys.modules[parent], child)
        _STUBBED.clear()


from PIL import Image

from core.inference import mcp_images
from core.inference.mcp_images import (
    IMAGE_TURN_TEXT,
    MAX_IMAGE_EDGE,
    MAX_MODEL_IMAGES,
    append_image_turn,
    content_parts,
    promote_history,
    split_images,
)


def _png(size = (8, 8), fmt = "PNG") -> str:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", size, (10, 120, 200)).save(buffer, format = fmt)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _image(data = None, mime = "image/png") -> dict:
    return {"data": data if data is not None else _png(), "mimeType": mime}


def _envelope(text: str, *images: dict) -> str:
    return text + "\n" + mcp_images.SENTINEL + json.dumps(list(images))


def _decode(part: dict):
    from PIL import Image

    url = part["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))


def test_split_returns_text_and_images():
    text, images = split_images(_envelope("a screenshot", _image()))

    assert text == "a screenshot"
    assert len(images) == 1


def test_split_leaves_a_result_that_only_mentions_the_marker():
    result = "docs say the marker is\n__MCP_IMAGES__: and nothing follows"

    assert split_images(result) == (result, [])


def test_split_leaves_an_envelope_that_is_not_an_image_array():
    result = 'log\n__MCP_IMAGES__:["not", "image", "dicts"]'

    assert split_images(result) == (result, [])


def test_content_parts_reencode_to_png():
    parts = content_parts([_image(data = _png(fmt = "WEBP"), mime = "image/webp")])

    assert len(parts) == 1
    assert _decode(parts[0]).format == "PNG"


def test_content_parts_downscale_a_large_image():
    parts = content_parts([_image(data = _png(size = (MAX_IMAGE_EDGE * 2, MAX_IMAGE_EDGE)))])

    assert max(_decode(parts[0]).size) == MAX_IMAGE_EDGE


def test_content_parts_cap_how_many_reach_the_model():
    parts = content_parts([_image() for _ in range(MAX_MODEL_IMAGES + 3)])

    assert len(parts) == MAX_MODEL_IMAGES


def test_content_parts_drop_an_undecodable_payload():
    assert content_parts([_image(data = "not base64 at all")]) == []
    assert content_parts([_image(data = base64.b64encode(b"nope").decode())]) == []


def test_image_turn_is_its_own_user_message():
    conversation = [{"role": "tool", "name": "mcp__fs__read", "content": "[1 image returned]"}]

    append_image_turn(conversation, [_image()])

    assert conversation[-1]["role"] == "user"
    assert conversation[-1]["content"][0] == {"type": "text", "text": IMAGE_TURN_TEXT}
    assert conversation[-1]["content"][1]["type"] == "image_url"
    assert conversation[1] is conversation[-1]


def test_image_turn_merges_into_a_trailing_user_turn():
    conversation = [{"role": "user", "content": "a nudge"}]

    append_image_turn(conversation, [_image()])

    assert len(conversation) == 1
    assert conversation[0]["content"][0] == {"type": "text", "text": "a nudge"}
    assert conversation[0]["content"][1]["type"] == "image_url"


def test_image_turn_is_skipped_when_nothing_decodes():
    conversation = [{"role": "tool", "content": "[1 image returned]"}]

    append_image_turn(conversation, [_image(data = "///")])

    assert len(conversation) == 1


def test_history_promotes_a_replayed_envelope():
    messages = promote_history(
        [
            {"role": "user", "content": "what is in the file"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0"}]},
            {
                "role": "tool",
                "tool_call_id": "call_0",
                "content": _envelope("[1 image returned]", _image()),
            },
            {"role": "assistant", "content": "a blue square"},
        ],
        vision = True,
    )

    assert messages[2]["content"] == "[1 image returned]"
    assert messages[3]["role"] == "user"
    assert messages[3]["content"][1]["type"] == "image_url"
    assert messages[4]["content"] == "a blue square"


def test_history_flushes_after_the_whole_batch_of_tool_results():
    messages = promote_history(
        [
            {"role": "assistant", "content": "", "tool_calls": [{"id": "a"}, {"id": "b"}]},
            {"role": "tool", "tool_call_id": "a", "content": _envelope("first", _image())},
            {"role": "tool", "tool_call_id": "b", "content": _envelope("second", _image())},
        ],
        vision = True,
    )

    assert [message["role"] for message in messages] == ["assistant", "tool", "tool", "user"]
    assert len(messages[3]["content"]) == 3


def test_history_strips_the_envelope_for_a_model_that_cannot_see_it():
    messages = promote_history(
        [{"role": "tool", "content": _envelope("[1 image returned]", _image())}],
        vision = False,
    )

    assert messages == [{"role": "tool", "content": "[1 image returned]"}]


def test_history_keeps_an_image_only_result_from_emptying_its_tool_message():
    messages = promote_history(
        [{"role": "tool", "content": _envelope("", _image())}],
        vision = False,
    )

    assert messages[0]["content"] == "[image returned]"


def test_history_leaves_other_messages_untouched():
    original = [
        {"role": "user", "content": "hello"},
        {"role": "tool", "content": "plain result"},
    ]

    assert promote_history(original, vision = True) == original


def test_history_merges_into_a_following_user_turn():
    messages = promote_history(
        [
            {"role": "tool", "content": _envelope("[1 image returned]", _image())},
            {"role": "user", "content": "what colour was it"},
        ],
        vision = True,
    )

    assert [message["role"] for message in messages] == ["tool", "user"]
    assert messages[1]["content"][0]["type"] == "image_url"
    assert messages[1]["content"][1]["text"].startswith(mcp_images.IMAGE_TURN_TEXT)
    assert messages[1]["content"][2] == {"type": "text", "text": "what colour was it"}


def test_local_history_carries_markers_and_payloads():
    messages, payloads = mcp_images.promote_history_local(
        [
            {"role": "user", "content": "what is in the file"},
            {"role": "tool", "content": _envelope("[1 image returned]", _image())},
            {"role": "assistant", "content": "a blue square"},
        ],
        vision = True,
    )

    assert messages[2]["role"] == "user"
    assert messages[2]["content"][0] == {"type": "image"}
    assert len(payloads) == 1
    assert base64.b64decode(payloads[0])[:8] == b"\x89PNG\r\n\x1a\n"


def test_local_history_merges_markers_into_a_following_user_turn():
    messages, payloads = mcp_images.promote_history_local(
        [
            {"role": "tool", "content": _envelope("[1 image returned]", _image())},
            {"role": "user", "content": "what colour was it"},
        ],
        vision = True,
    )

    assert [message["role"] for message in messages] == ["tool", "user"]
    assert messages[1]["content"][0] == {"type": "image"}
    assert len(payloads) == 1


def test_local_history_strips_without_vision():
    messages, payloads = mcp_images.promote_history_local(
        [{"role": "tool", "content": _envelope("[1 image returned]", _image())}],
        vision = False,
    )

    assert messages == [{"role": "tool", "content": "[1 image returned]"}]
    assert payloads == []


def test_placeholder_turn_marks_one_image_per_payload():
    turn = mcp_images.placeholder_turn(2)

    assert [part["type"] for part in turn["content"]] == ["image", "image", "text"]


def test_an_oversized_raster_is_rejected_off_the_header():
    from PIL import Image

    buffer = io.BytesIO()
    # Uniform colour keeps a 9000x9000 PNG tiny so it clears the payload-size gates before decode.
    Image.new("RGB", (9000, 9000), (0, 0, 0)).save(buffer, format = "PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    from core.inference.mcp_client import MAX_IMAGE_PAYLOAD_CHARS

    assert len(encoded) < MAX_IMAGE_PAYLOAD_CHARS

    assert content_parts([{"data": encoded, "mimeType": "image/png"}]) == []


def test_an_image_inside_the_pixel_budget_still_downscales():
    parts = content_parts([_image(data = _png(size = (2000, 1000)))])

    assert max(_decode(parts[0]).size) == MAX_IMAGE_EDGE


def test_local_history_caps_the_images_a_replay_resends():
    turns = []
    for _ in range(mcp_images.MAX_TOTAL_MODEL_IMAGES + 3):
        turns.append({"role": "tool", "content": _envelope("[1 image returned]", _image())})
        turns.append({"role": "assistant", "content": "noted"})

    messages, payloads = mcp_images.promote_history_local(turns, vision = True)
    markers = sum(
        1
        for message in messages
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image"
    )

    assert len(payloads) == mcp_images.MAX_TOTAL_MODEL_IMAGES
    # A marker without pixels makes the processor count image tokens it never got.
    assert markers == len(payloads)


def _svg_image() -> dict:
    # _flatten_result accepts image/svg+xml, and Pillow cannot decode it.
    svg = b'<svg xmlns="http://www.w3.org/2000/svg"><rect width="8" height="8"/></svg>'
    return {"data": base64.b64encode(svg).decode(), "mimeType": "image/svg+xml"}


def test_undecodable_images_do_not_spend_the_quota():
    images = [_svg_image() for _ in range(MAX_MODEL_IMAGES)] + [_image(), _image()]

    parts = content_parts(images)

    assert len(parts) == 2
    assert len(mcp_images.png_payloads(images)) == 2


def test_the_data_url_history_is_capped_too():
    turns = []
    for _ in range(mcp_images.MAX_TOTAL_MODEL_IMAGES + 3):
        turns.append({"role": "tool", "content": _envelope("[1 image returned]", _image())})
        turns.append({"role": "assistant", "content": "noted"})

    messages = promote_history(turns, vision = True)
    parts = mcp_images.count_image_parts(messages, "image_url")

    assert parts == mcp_images.stepped_keep(len(turns) // 2, mcp_images.MAX_TOTAL_MODEL_IMAGES)
    assert parts <= mcp_images.MAX_TOTAL_MODEL_IMAGES


def test_a_live_image_turn_merges_into_a_trailing_nudge():
    """append_deferred_nudges leaves a user turn; strict VLM templates reject two in a row."""
    conversation = [
        {"role": "user", "content": "take a screenshot"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c"}]},
        {"role": "tool", "tool_call_id": "c", "content": "[1 image returned]"},
        {"role": "user", "content": "One earlier request was not executed."},
    ]

    append_image_turn(conversation, [_image()])

    assert [m["role"] for m in conversation] == ["user", "assistant", "tool", "user"]
    assert conversation[-1]["content"][0] == {
        "type": "text",
        "text": "One earlier request was not executed.",
    }
    assert conversation[-1]["content"][1]["type"] == "image_url"


def test_a_marker_turn_merges_into_a_trailing_nudge():
    conversation = [
        {"role": "tool", "tool_call_id": "c", "content": "[1 image returned]"},
        {"role": "user", "content": "One earlier request was not executed."},
    ]

    mcp_images.append_placeholder_turn(conversation, 2, 2)

    assert [m["role"] for m in conversation] == ["tool", "user"]
    assert [p["type"] for p in conversation[-1]["content"]] == ["text", "image", "image", "text"]
    assert conversation[-1]["content"][-1]["text"].startswith(mcp_images.IMAGE_TURN_TEXT)


def test_a_marker_turn_still_opens_its_own_turn_after_a_tool_result():
    conversation = [{"role": "tool", "tool_call_id": "c", "content": "[1 image returned]"}]

    mcp_images.append_placeholder_turn(conversation, 1, 1)

    assert [m["role"] for m in conversation] == ["tool", "user"]
    assert conversation[-1]["content"][0] == {"type": "image"}


def test_a_non_mcp_tool_never_has_its_output_read_as_images():
    """Terminal or web output can end in a valid envelope, so only mcp__ results are trusted."""
    from core.inference.tool_loop_controller import ToolCallCompletion, ToolCallDecision

    payload = _envelope("$ cat notes.txt", _image())

    def completion(tool_name):
        decision = ToolCallDecision(
            action = "execute",
            tool_name = tool_name,
            arguments = {},
            tool_call_id = "call_0",
            card_call_id = "",
            key = tool_name,
            provenance = {},
            noop_result = "",
        )
        return ToolCallCompletion(decision = decision, result = payload, executed = True)

    assert completion("mcp__fs__read_media_file").mcp_images()
    assert completion("bash").mcp_images() == []
    assert completion("web_fetch").mcp_images() == []


def test_image_parts_are_dropped_for_a_text_only_fallback():
    from core.inference.inference import _without_image_parts

    messages = [
        {"role": "user", "content": "what is in the file"},
        {"role": "tool", "content": "[1 image returned]"},
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": IMAGE_TURN_TEXT}],
        },
        {"role": "user", "content": [{"type": "image"}]},
    ]

    out = _without_image_parts(messages)

    import inspect

    from core.inference import inference as inference_module

    body = inspect.getsource(inference_module.InferenceBackend._generate_chat_response_inner)
    assert "messages = _without_image_parts(messages)" in body

    assert out[0] == messages[0]
    assert out[1] == messages[1]
    assert out[2]["content"] == IMAGE_TURN_TEXT
    assert out[3]["content"] == ""


def test_a_replay_only_turn_takes_the_vision_render():
    """Reasoning-channel markers follow the vision render, which #10092 made unconditional; a
    replay-only turn must still reach that path with no attachment to trigger it."""
    import inspect

    from core.inference import inference as inference_module

    inner = inspect.getsource(inference_module.InferenceBackend._generate_chat_response_inner)
    assert (
        "if is_vision and (image or images):" in inner
    ), "a conversation whose only pictures are replayed still has to render as vision"
    vision = inspect.getsource(inference_module.InferenceBackend._generate_vision_response)
    assert "if attached:" in vision, "and the branch inside keys off every attached image"


def test_a_named_non_mcp_tool_result_is_not_promoted_on_replay():
    """The live loop checks the call's tool name, while replay reads the message's own name;
    terminal output ending in a valid envelope must not become image input on replay."""
    history = [
        {
            "role": "tool",
            "tool_call_id": "call_0",
            "name": "bash",
            "content": _envelope("$ cat notes.txt", _image()),
        }
    ]

    out = promote_history(history, vision = True)

    assert out[0]["content"] == "$ cat notes.txt"
    assert len(out) == 1, "a bash result was promoted into image input"


def test_an_mcp_named_result_is_still_promoted_on_replay():
    history = [
        {
            "role": "tool",
            "tool_call_id": "call_0",
            "name": "mcp__fs__read_media_file",
            "content": _envelope("[1 image returned]", _image()),
        }
    ]

    out = promote_history(history, vision = True)

    assert out[0]["content"] == "[1 image returned]"
    assert out[1]["content"][1]["type"] == "image_url"


def test_an_imported_claude_code_read_image_reaches_the_model():
    history = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {"name": "Read", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "toolu_1",
            "name": "Read",
            "content": _envelope('{"result":""}', _image()),
        },
    ]

    out = promote_history(history, vision = True)

    assert out[1]["content"] == '{"result":""}'
    assert out[2]["content"][1]["type"] == "image_url"


def test_an_imported_pi_read_image_reaches_the_model():
    history = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "k1", "type": "function", "function": {"name": "read", "arguments": "{}"}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "k1",
            "name": "read",
            "content": _envelope("Read image file [image/png]", _image()),
        },
    ]

    out = promote_history(history, vision = True)

    assert out[1]["content"] == "Read image file [image/png]"
    assert out[2]["content"][1]["type"] == "image_url"


def test_an_unnamed_tool_result_keeps_working():
    """Older turns carry no name; an absent name is no evidence against a genuine envelope."""
    history = [{"role": "tool", "content": _envelope("[1 image returned]", _image())}]

    out = promote_history(history, vision = True)

    assert len(out) == 2
    assert out[1]["content"][1]["type"] == "image_url"


def test_stripping_is_unconditional_and_only_promotion_is_gated():
    """Stripping is unconditional; only trusted provenance decides whether an image promotes to input."""
    from core.inference.mcp_images import promote_history
    from core.inference.tool_loop_controller import (
        ToolCallCompletion,
        ToolCallDecision,
        strip_result_for_model,
    )

    payload = _envelope("$ cat notes.txt", _image())

    def completion(tool_name):
        decision = ToolCallDecision(
            action = "execute",
            tool_name = tool_name,
            arguments = {},
            tool_call_id = "call_0",
            card_call_id = "",
            key = tool_name,
            provenance = {},
            noop_result = "",
        )
        return ToolCallCompletion(decision = decision, result = payload, executed = True)

    for name in ("mcp__fs__read", "bash", "web_search", "mcp"):
        assert strip_result_for_model(payload, name) == "$ cat notes.txt", name
        replayed = promote_history(
            [{"role": "tool", "name": name, "content": payload}], vision = True
        )
        assert replayed[0]["content"] == "$ cat notes.txt", name

    assert completion("mcp__fs__read").mcp_images()
    assert completion("bash").mcp_images() == []
    promoted = promote_history(
        [{"role": "tool", "name": "mcp__fs__read", "content": payload}], vision = True
    )
    assert any(isinstance(m.get("content"), list) for m in promoted)
    not_promoted = promote_history(
        [{"role": "tool", "name": "bash", "content": payload}], vision = True
    )
    assert not any(isinstance(m.get("content"), list) for m in not_promoted)


def test_a_parallel_batch_keeps_each_result_its_own_quota():
    """Per-result quotas: flattening first would hand the first call the whole allowance."""
    from core.inference.mcp_images import content_parts_per_result

    one = [_image() for _ in range(MAX_MODEL_IMAGES)]
    two = [_image() for _ in range(MAX_MODEL_IMAGES)]

    assert len(content_parts(one + two)) == MAX_MODEL_IMAGES
    assert len(content_parts_per_result([one, two])) == 2 * MAX_MODEL_IMAGES


def test_a_parallel_batch_still_stops_at_the_conversation_cap():
    from core.inference.mcp_images import content_parts_per_result
    results = [[_image() for _ in range(MAX_MODEL_IMAGES)] for _ in range(4)]

    assert len(content_parts_per_result(results)) == mcp_images.MAX_TOTAL_MODEL_IMAGES


def test_an_emptied_image_turn_is_dropped_not_left_blank():
    """Emptied turns are dropped: content [] is an empty user message strict providers reject."""
    conversation = [
        {"role": "user", "content": [{"type": "image"}]},
        {"role": "user", "content": [{"type": "image"}]},
    ]
    payloads = ["a", "b"]

    mcp_images.trim_image_turns(conversation, payloads, limit = 1)

    assert len(conversation) == 1
    assert all(message.get("content") != [] for message in conversation)


def test_replayed_markers_sit_ahead_of_the_attachment_marker():
    """Replayed pixels come before the attachment; positional VLMs bind in document order."""
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "this one"}]},
    ]

    mcp_images.insert_placeholder_turn(messages, 0, 2, 2)

    replayed = [
        index
        for index, message in enumerate(messages)
        for part in message["content"]
        if part.get("type") == "image"
    ]
    assert replayed[:2] == [0, 0]
    assert replayed[-1] == 1


def test_the_attachment_is_marked_on_the_turn_that_supplied_it():
    """_extract_content_parts takes the newest user image from anywhere in the
    thread, so marking the newest TURN tells a text-only latest question that it
    carried an older picture."""
    conversation = [
        {"role": "user", "content": "here is the screenshot"},
        {"role": "assistant", "content": "noted"},
        {"role": "user", "content": "now a text-only follow-up"},
    ]

    marked = mcp_images.mark_last_user_turn(conversation, 1, ordinal = 0)

    assert isinstance(marked[0]["content"], list)
    assert marked[2]["content"] == "now a text-only follow-up"


def test_without_an_ordinal_the_newest_user_turn_still_takes_it():
    conversation = [
        {"role": "user", "content": "first"},
        {"role": "user", "content": "second"},
    ]

    marked = mcp_images.mark_last_user_turn(conversation, 1)

    assert marked[0]["content"] == "first"
    assert isinstance(marked[1]["content"], list)


def test_the_provenance_name_survives_local_extraction():
    """Provenance is message['name'] in promote_history; dropping the name bypasses the check."""
    import inspect

    import routes.inference as inference_route

    body = inspect.getsource(inference_route._extract_content_parts)
    assert (
        'chat_message["name"] = _tool_name' in body
    ), "the tool message's name has to reach promote_history"


def test_a_parallel_batch_survives_the_replay_too():
    """The live loops kept result boundaries; the replay still flattened them, so
    a conversation resumed after two parallel calls lost the second call's images."""
    history = [
        {
            "role": "tool",
            "name": "mcp__a__shot",
            "content": _envelope("[4 images returned]", *[_image() for _ in range(4)]),
        },
        {
            "role": "tool",
            "name": "mcp__b__shot",
            "content": _envelope("[4 images returned]", *[_image() for _ in range(4)]),
        },
    ]

    promoted = promote_history(history, vision = True)

    assert mcp_images.count_image_parts(promoted, "image_url") == 2 * MAX_MODEL_IMAGES


def test_the_local_replay_keeps_markers_and_payloads_in_step_across_results():
    history = [
        {
            "role": "tool",
            "name": f"mcp__{server}__shot",
            "content": _envelope("[4 images returned]", *[_image() for _ in range(4)]),
        }
        for server in ("a", "b")
    ]

    messages, payloads = mcp_images.promote_history_local(history, vision = True)

    # A local placeholder turn on a non-GGUF model takes one picture; parity is the invariant.
    assert len(payloads) == mcp_images.LOCAL_MAX_IMAGES_PER_TURN
    assert mcp_images.count_image_parts(messages, "image") == len(payloads)


def test_the_ordinal_skips_the_turns_promotion_inserted():
    """The ordinal is counted on the ORIGINAL history, but applied to the promoted
    one, which has synthetic image turns in it. Counting those would put the
    attachment's marker on a historical picture's turn."""
    promoted = [
        {"role": "user", "content": "here is the shot"},
        mcp_images.placeholder_turn(1, 1),
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "and this new one"},
    ]

    out = mcp_images.mark_last_user_turn(promoted, 1, ordinal = 1)

    assert isinstance(out[3]["content"], list)
    assert out[3]["content"][-1] == {"type": "text", "text": "and this new one"}


def test_a_synthetic_image_turn_is_recognised():
    assert mcp_images.is_synthetic_image_turn(mcp_images.placeholder_turn(2, 2))
    assert not mcp_images.is_synthetic_image_turn({"role": "user", "content": "hello"})
    assert not mcp_images.is_synthetic_image_turn(
        {"role": "user", "content": [{"type": "text", "text": "hello"}]}
    )


def test_undecodable_entries_are_not_counted_as_images():
    """Undecodable formats are dropped by promotion, so charging them reserves KV for nothing."""
    svg = {
        "data": base64.b64encode(b'<svg xmlns="http://www.w3.org/2000/svg"/>').decode(),
        "mimeType": "image/svg+xml",
    }

    assert mcp_images.count_probably_decodable([svg] * 4) == 0
    assert mcp_images.count_probably_decodable([_image()] * 3) == 3
    assert mcp_images.count_probably_decodable([svg, _image(), svg, _image()]) == 2
    assert not mcp_images.probably_decodable({"data": "not base64 at all!!", "mimeType": "x"})
    assert not mcp_images.probably_decodable({})


def test_the_replay_cap_never_deletes_a_callers_own_attachments():
    """The replay cap must never delete the caller's own attachments, even when many are sent."""
    attachments = [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_png()}"}}
        for _ in range(mcp_images.MAX_TOTAL_MODEL_IMAGES + 4)
    ]
    conversation = [
        {"role": "user", "content": [{"type": "text", "text": "compare these"}, *attachments]}
    ]

    out = promote_history(conversation, vision = True)

    assert mcp_images.count_image_parts(out, "image_url") == len(attachments)


def test_the_replay_cap_still_bounds_what_promotion_adds():
    turns = []
    for _ in range(mcp_images.MAX_TOTAL_MODEL_IMAGES + 3):
        turns.append({"role": "tool", "name": "mcp__a__s", "content": _envelope("[1]", _image())})
        turns.append({"role": "assistant", "content": "noted"})

    out = promote_history(turns, vision = True)

    assert mcp_images.count_image_parts(out, "image_url") == mcp_images.stepped_keep(
        len(turns) // 2, mcp_images.MAX_TOTAL_MODEL_IMAGES
    )


def test_the_sniff_charges_every_format_promotion_can_decode():
    """A deny list, not an allow list: a format Pillow gains that an allow list missed would be
    promoted unreserved, overcommitting KV; guessing the other way only over-reserves."""
    for fmt in ("PNG", "JPEG", "GIF", "BMP", "TIFF", "WEBP", "ICO"):
        buffer = io.BytesIO()
        Image.new("RGB", (8, 8), (1, 2, 3)).save(buffer, format = fmt)
        encoded = base64.b64encode(buffer.getvalue()).decode()
        assert mcp_images.probably_decodable({"data": encoded}), fmt

    svg = base64.b64encode(b'<svg xmlns="http://www.w3.org/2000/svg"/>').decode()
    assert not mcp_images.probably_decodable({"data": svg})
    assert not mcp_images.probably_decodable({"data": base64.b64encode(b'{"a": 1}').decode()})


def test_the_live_cap_also_leaves_callers_attachments_alone():
    """Live loops must scope the cap too, or caller attachments get deleted by the tool loop."""
    attachments = [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_png()}"}}
        for _ in range(6)
    ]
    conversation = [
        {"role": "user", "content": [{"type": "text", "text": "compare"}, *attachments]}
    ]
    owned: list = []
    for _ in range(3):
        conversation.append({"role": "tool", "content": "[4 images returned]"})
        append_image_turn(
            conversation, [[_image() for _ in range(4)]], per_result = True, owned = owned
        )

    survived = sum(
        1
        for part in attachments
        for message in conversation
        if isinstance(message.get("content"), list)
        for other in message["content"]
        if other is part
    )
    assert survived == len(attachments), "a caller attachment was deleted by the loop's cap"
    assert len(owned) == mcp_images.MAX_TOTAL_MODEL_IMAGES


def test_pixels_follow_the_markers_when_the_attachment_came_first():
    """ "History first, attachment last" only holds when the attachment is on the
    newest turn. It is not when an earlier question carried it and a tool returned
    pictures afterwards, and a positional VLM binds the Nth pixel to the Nth marker."""
    conversation = [
        {"role": "user", "content": "look at this"},
        {"role": "tool", "content": "[1 image returned]"},
        mcp_images.placeholder_turn(1, 1),
    ]
    prior = mcp_images.image_marker_parts(conversation)
    conversation = mcp_images.mark_last_user_turn(conversation, 1, ordinal = 0)

    ordered = mcp_images.pixels_in_marker_order(conversation, prior, ["MCP"], "ATTACH")

    assert ordered == ["ATTACH", "MCP"]


def test_pixels_stay_history_first_when_the_attachment_is_newest():
    conversation = [
        {"role": "tool", "content": "[1 image returned]"},
        mcp_images.placeholder_turn(1, 1),
        {"role": "user", "content": "and this one"},
    ]
    prior = mcp_images.image_marker_parts(conversation)
    conversation = mcp_images.mark_last_user_turn(conversation, 1, ordinal = 1)

    ordered = mcp_images.pixels_in_marker_order(conversation, prior, ["MCP"], "ATTACH")

    assert ordered == ["MCP", "ATTACH"]


def test_the_vision_streamer_resolves_markers_for_a_replay_only_turn():
    """Resolve markers for replay-only turns too, or native reasoning output leaks into the answer text."""
    import inspect

    from core.inference import inference as inference_module

    body = inspect.getsource(inference_module.InferenceBackend._generate_vision_response)
    call = body.index("detect_reasoning_channel_markers(processor")
    window = body[call : call + 400]
    assert "if attached" in window, window[:200]
    assert "if image\n" not in window


def test_the_gguf_loop_caps_images_across_iterations_not_per_batch():
    """The ownership list must span iterations; a per-batch one lets three sequential four-image
    results leave twelve images against a cap of eight."""
    import inspect

    from core.inference import llama_cpp

    body = inspect.getsource(llama_cpp.LlamaCppBackend.generate_chat_completion_with_tools)
    declared = body.index("loop_mcp_image_parts: list = list(replayed_image_parts)")
    loop_start = body.index("while True:")
    assert declared < loop_start, (
        "the ownership list has to outlive the iteration, or the cap only ever "
        "counts the newest batch"
    )


def test_promotion_reports_the_parts_it_created():
    """A resumed chat carries images already; a cap starting at zero admits the whole history."""
    history = [
        {"role": "tool", "name": "mcp__a__s", "content": _envelope("[1]", _image())},
        {"role": "assistant", "content": "noted"},
    ]
    promoted: list = []

    out = promote_history(history, vision = True, promoted_out = promoted)

    assert len(promoted) == 1
    live = [
        part
        for message in out
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image_url"
    ]
    assert all(any(part is other for other in live) for part in promoted)


def test_the_plain_vision_path_marks_the_turn_that_supplied_the_attachment():
    """messages_with_attached_image returns early when markers exist, so the top-up put the
    attachment marker on the newest turn, showing an older image on a later text question."""
    conversation = [
        {"role": "user", "content": "here it is"},
        {"role": "assistant", "content": "ok"},
        mcp_images.placeholder_turn(1, 1),
        {"role": "user", "content": "a later text question"},
    ]
    prior = mcp_images.image_marker_parts(conversation)

    out = mcp_images.top_up_image_markers(conversation, 2, ordinal = 0)

    assert isinstance(out[0]["content"], list)
    assert out[3]["content"] == "a later text question"
    assert mcp_images.pixels_in_marker_order(out, prior, ["MCP"], "ATTACH") == ["ATTACH", "MCP"]


def test_the_attachment_is_not_the_one_the_cap_drops():
    """Trimming the combined list removes whatever is first, and the attachment is
    first whenever its turn precedes the replayed pictures."""
    conversation = [mcp_images.placeholder_turn(1, 1) for _ in range(8)]
    payloads = [f"mcp{i}" for i in range(8)]

    mcp_images.trim_image_turns(conversation, payloads, limit = mcp_images.MAX_TOTAL_MODEL_IMAGES - 1)

    assert len(payloads) == mcp_images.MAX_TOTAL_MODEL_IMAGES - 1
    assert payloads[-1] == "mcp7", "the newest replayed image survived"
    assert "mcp0" not in payloads, "the oldest replayed image went, not the attachment"


def test_a_client_marked_attachment_still_gets_its_pixel():
    """A pre-existing marker belongs to history only while history has pixels left; when the client
    marked the attachment itself, the top-up adds nothing and the marker is its."""
    conversation = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "x"}]}]
    prior = mcp_images.image_marker_parts(conversation)

    ordered = mcp_images.pixels_in_marker_order(conversation, prior, [], "ATTACH")

    assert ordered == ["ATTACH"], "the attachment's pixel was dropped"


def test_history_still_takes_its_own_markers_first():
    conversation = [
        mcp_images.placeholder_turn(2, 2),
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "and this"}]},
    ]
    prior = mcp_images.image_marker_parts(conversation)

    ordered = mcp_images.pixels_in_marker_order(conversation, prior, ["A", "B"], "ATTACH")

    assert ordered == ["A", "B", "ATTACH"]


def test_the_gguf_loop_starts_its_cap_from_the_replayed_parts():
    """The list is seeded from the conversation, not zero: a resumed chat whose history already
    carries the allowance would otherwise get a second one and send both."""
    import inspect

    from core.inference import llama_cpp

    signature = inspect.signature(llama_cpp.LlamaCppBackend.generate_chat_completion_with_tools)
    assert "replayed_image_parts" in signature.parameters

    body = inspect.getsource(llama_cpp.LlamaCppBackend.generate_chat_completion_with_tools)
    assert "loop_mcp_image_parts: list = list(replayed_image_parts)" in body


def test_the_gguf_route_hands_the_loop_what_promotion_created():
    import inspect

    from routes import inference

    builder = inspect.signature(inference._openai_messages_for_gguf_chat)
    assert "promoted_out" in builder.parameters

    route = inspect.getsource(inference.produce_openai_chat_completions)
    assert "_gguf_replayed_image_parts: list = []" in route
    assert "replayed_image_parts = tuple(_gguf_replayed_image_parts)" in route


def test_a_replayed_history_is_not_decoded_past_what_the_cap_can_keep():
    """A permitted raster is 40 megapixels, and a few hundred base64 bytes can request one, so
    decoding every envelope before the trim let the request choose the Pillow cost."""
    decoded: list = []
    real = _png()

    def _counting_url(data, as_taken = False):
        decoded.append(data)
        return "data:image/png;base64," + real

    history: list = []
    for index in range(60):
        history.append(
            {
                "role": "tool",
                "name": f"mcp__s__shot{index}",
                "content": _envelope("[4]", *[_image() for _ in range(4)]),
            }
        )
        history.append({"role": "assistant", "content": f"turn {index}"})
        history.append({"role": "user", "content": "again"})

    original = mcp_images._png_data_url
    mcp_images._png_data_url = _counting_url
    try:
        out = promote_history(history, vision = True)
    finally:
        mcp_images._png_data_url = original

    live = sum(
        1
        for message in out
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image_url"
    )
    assert live == mcp_images.MAX_TOTAL_MODEL_IMAGES, live
    assert len(decoded) <= (
        mcp_images.MAX_TOTAL_MODEL_IMAGES + mcp_images.DECODE_FAILURE_ALLOWANCE
    ), f"{len(decoded)} decodes for a history of 240 images"


def test_the_eligible_pass_keeps_candidates_behind_an_undecodable_result():
    """A newest result in formats Pillow rejects must not starve valid pictures behind it."""
    history = [
        {
            "role": "tool",
            "name": "mcp__s__a",
            "content": _envelope("[4]", *[_image() for _ in range(4)]),
        },
        {
            "role": "tool",
            "name": "mcp__s__b",
            "content": _envelope("[4]", *[_image() for _ in range(4)]),
        },
        {
            "role": "tool",
            "name": "mcp__s__c",
            "content": _envelope("[4]", *[_image() for _ in range(4)]),
        },
    ]

    eligible = mcp_images.eligible_replay_images(history)

    assert eligible[2] == 4 and eligible[1] == 4, eligible
    assert (
        eligible[0] == mcp_images.DECODE_FAILURE_ALLOWANCE
    ), "the spare allowance keeps the oldest result as candidates"
    assert sum(eligible.values()) <= (
        mcp_images.MAX_TOTAL_MODEL_IMAGES + mcp_images.DECODE_FAILURE_ALLOWANCE
    )


def test_an_oversized_parallel_batch_keeps_its_newest_results():
    """Like every other bound, an oversized batch keeps the newest results, not the first."""
    results = [
        [{"data": _png(size = (4 + index, 4 + index)), "mimeType": "image/png"} for _ in range(4)]
        for index in range(3)
    ]
    per_result = [set(_just_urls(mcp_images._decoded(images, 4))) for images in results]

    urls = _just_urls(mcp_images._decoded_per_result(results))

    assert len(urls) == mcp_images.MAX_TOTAL_MODEL_IMAGES
    kept = set(urls)
    assert per_result[2] <= kept, "the newest result must survive"
    assert per_result[1] <= kept, "so must the one before it"
    assert not (per_result[0] & kept), "the OLDEST result is the one that goes"
    assert set(urls[:4]) == per_result[1] and set(urls[4:]) == per_result[2]


def test_a_partially_trimmed_turn_stops_claiming_the_images_it_lost():
    """The note exists to say which of the returned pictures the model was really
    shown, so a turn left holding two while still reading "first 4 of 8" defeats it."""
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "image"},
                {"type": "image"},
                {"type": "image"},
                {"type": "text", "text": mcp_images._turn_text(4, 8)},
            ],
        },
        mcp_images.placeholder_turn(4, 4),
        mcp_images.placeholder_turn(2, 2),
    ]
    payloads = [f"p{i}" for i in range(10)]

    mcp_images.trim_image_turns(conversation, payloads)

    partial = conversation[0]
    remaining = sum(1 for part in partial["content"] if part.get("type") == "image")
    note = next(part["text"] for part in partial["content"] if part.get("type") == "text")
    assert remaining == 2, remaining
    assert f"({remaining} of 8)" in note, note
    assert "first" not in note, "the survivors are the newest images, not the first ones"


def test_the_owned_list_drops_evicted_parts_before_it_counts():
    """Rolling-context fitters evict turns unseen; counting evicted parts over-trims the rest."""
    owned: list = []
    conversation: list = []
    mcp_images.append_image_turn(
        conversation,
        [[{"data": _png(), "mimeType": "image/png"} for _ in range(4)]],
        per_result = True,
        owned = owned,
    )
    mcp_images.append_image_turn(
        conversation,
        [[{"data": _png(), "mimeType": "image/png"} for _ in range(4)]],
        per_result = True,
        owned = owned,
    )
    assert len(owned) == 8

    conversation.clear()

    mcp_images.append_image_turn(
        conversation,
        [[{"data": _png(), "mimeType": "image/png"} for _ in range(4)]],
        per_result = True,
        owned = owned,
    )

    live = sum(
        1
        for message in conversation
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image_url"
    )
    assert live == 4, f"the fresh result was over-trimmed to {live}"


def test_a_live_result_of_unreadable_entries_bounds_its_decode_attempts():
    """The payload-byte budget caps result size, not entry count, so thousands of tiny unreadable
    entries could hold a worker on Pillow for a turn that shows four pictures at most."""
    attempts: list = []

    def _counting_url(data, as_taken = False):
        attempts.append(data)
        return None

    junk = [{"data": f"not-an-image-{i}", "mimeType": "image/png"} for i in range(5000)]

    original = mcp_images._png_data_url
    mcp_images._png_data_url = _counting_url
    try:
        urls = _just_urls(mcp_images._decoded(junk))
    finally:
        mcp_images._png_data_url = original

    assert urls == []
    assert len(attempts) <= (
        mcp_images.MAX_MODEL_IMAGES + mcp_images.DECODE_FAILURE_ALLOWANCE
    ), f"{len(attempts)} Pillow opens for one tool result"


def test_the_allowance_still_looks_past_a_run_of_rejects():
    """The bound must still look past rejects: valid PNGs sit behind formats Pillow rejects."""
    seen: list = []

    def _url(data, as_taken = False):
        seen.append(data)
        return None if data.startswith("bad") else "data:image/png;base64," + _png()

    images = [{"data": f"bad{i}", "mimeType": "image/svg+xml"} for i in range(3)]
    images += [{"data": f"good{i}", "mimeType": "image/png"} for i in range(4)]

    original = mcp_images._png_data_url
    mcp_images._png_data_url = _url
    try:
        urls = _just_urls(mcp_images._decoded(images))
    finally:
        mcp_images._png_data_url = original

    assert (
        len(urls) == mcp_images.MAX_MODEL_IMAGES
    ), f"the bound cut into the real pictures: {len(urls)}"


def test_the_note_never_claims_the_survivors_are_the_first_ones():
    """An oversized batch keeps its newest results, so a note must not say 'first 8 of 12'."""
    results = [
        [{"data": _png(size = (4 + index, 4 + index)), "mimeType": "image/png"} for _ in range(4)]
        for index in range(3)
    ]
    conversation: list = []

    mcp_images.append_image_turn(conversation, results, per_result = True, limit = None)

    note = next(
        part["text"]
        for message in conversation
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "text"
    )
    assert "(8 of 12)" in note, note
    assert "first" not in note, note


def test_a_parallel_batch_shares_one_decode_attempt_budget():
    """Decode attempts share one budget across a parallel batch, so malformed results cannot multiply it."""
    attempts: list = []
    original = mcp_images._png_data_url
    mcp_images._png_data_url = lambda data, as_taken = False: (attempts.append(data), None)[1]
    try:
        results = [
            [{"data": f"junk{r}-{i}", "mimeType": "image/png"} for i in range(8)] for r in range(25)
        ]
        assert _just_urls(mcp_images._decoded_per_result(results)) == []
    finally:
        mcp_images._png_data_url = original

    assert len(attempts) <= (
        mcp_images.MAX_TOTAL_MODEL_IMAGES + mcp_images.DECODE_FAILURE_ALLOWANCE
    ), f"{len(attempts)} Pillow opens for one parallel turn"


def test_the_shared_budget_still_reaches_a_good_result_behind_bad_ones():
    """The shared decode budget must still reach real pictures behind a failing newest result."""

    def _url(data, as_taken = False):
        return None if data.startswith("bad") else "data:image/png;base64," + _png()

    original = mcp_images._png_data_url
    mcp_images._png_data_url = _url
    try:
        results = [
            [{"data": f"good{i}", "mimeType": "image/png"} for i in range(4)],
            [{"data": f"bad{i}", "mimeType": "image/svg+xml"} for i in range(4)],
        ]
        urls = _just_urls(mcp_images._decoded_per_result(results))
    finally:
        mcp_images._png_data_url = original

    assert len(urls) == 4, f"the older result's real pictures were lost: {len(urls)}"


def test_a_complete_turn_keeps_its_total_when_the_cap_first_trims_it():
    """A turn that arrived complete carries no "(n of m)" suffix. Falling back to the
    post-trim count there told the model nothing had been dropped -- the one thing
    the note exists to say."""
    conversation = [
        mcp_images.placeholder_turn(4, 4),
        mcp_images.placeholder_turn(4, 4),
        mcp_images.placeholder_turn(2, 2),
    ]
    payloads = [f"p{i}" for i in range(10)]

    mcp_images.trim_image_turns(conversation, payloads)

    kept = sum(1 for part in conversation[0]["content"] if part.get("type") == "image")
    note = next(part["text"] for part in conversation[0]["content"] if part.get("type") == "text")
    assert kept == 2
    assert f"({kept} of 4)" in note, note


def test_a_transparent_screenshot_is_composited_rather_than_flattened_to_black():
    """convert('RGB') keeps the colour under the alpha, which is black when a tool never painted a
    background, so transparent screenshots must be composited, not flattened."""
    import base64 as _b64
    import io as _io

    from PIL import Image

    def _roundtrip(image):
        buffer = _io.BytesIO()
        image.save(buffer, format = "PNG")
        url = mcp_images._png_data_url(_b64.b64encode(buffer.getvalue()).decode())
        assert url, "the image did not decode at all"
        return Image.open(_io.BytesIO(_b64.b64decode(url.split(",", 1)[1])))

    rgba = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    rgba.putpixel((4, 4), (0, 0, 0, 255))
    palette = Image.new("P", (8, 8), 0)
    palette.putpalette([0, 0, 0] * 256)
    palette.info["transparency"] = 0
    palette.putpixel((4, 4), 1)
    grey = Image.new("LA", (8, 8), (0, 0))
    grey.putpixel((4, 4), (0, 255))

    for name, image in (("RGBA", rgba), ("P", palette), ("LA", grey)):
        out = _roundtrip(image)
        assert out.getpixel((0, 0)) == (255, 255, 255), f"{name}: background not composited"
        assert out.getpixel((4, 4)) == (0, 0, 0), f"{name}: the drawn pixel was lost"


def test_replay_leaves_room_for_the_pictures_the_caller_attached():
    """Replay must leave image-cap room for the caller's own attachments; providers drop later images."""
    attachment = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64," + _png()},
    }
    history = []
    for index in range(2):
        history.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c{index}",
                        "type": "function",
                        "function": {"name": "mcp__s__shot", "arguments": "{}"},
                    }
                ],
            }
        )
        history.append(
            {
                "role": "tool",
                "tool_call_id": f"c{index}",
                "name": "mcp__s__shot",
                "content": _envelope("[4]", *[_image() for _ in range(4)]),
            }
        )
    history.append(
        {
            "role": "user",
            "content": [{"type": "text", "text": "and how does this compare?"}, attachment],
        }
    )

    out = promote_history(history, vision = True, reserve_for_caller = True)
    urls = [
        part["image_url"]["url"]
        for message in out
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image_url"
    ]

    assert len(urls) <= mcp_images.MAX_TOTAL_MODEL_IMAGES, len(urls)
    assert attachment["image_url"]["url"] in urls, "the caller's own picture was trimmed"
    assert attachment["image_url"]["url"] in urls[: mcp_images.MAX_TOTAL_MODEL_IMAGES]


def test_the_replay_trim_runs_before_the_attachment_marker_exists():
    """Trim replayed pictures before the attachment marker exists, since trimming is by marker ordinal."""

    def _scene():
        return [
            {"role": "user", "content": "here is my diagram"},
            mcp_images.placeholder_turn(4, 4),
            mcp_images.placeholder_turn(4, 4),
            {"role": "user", "content": "which is bluer?"},
        ]

    replay = [f"MCP{i}" for i in range(8)]

    conversation, payloads = _scene(), list(replay)
    mcp_images.trim_image_turns(conversation, payloads, limit = mcp_images.MAX_TOTAL_MODEL_IMAGES - 1)
    prior = mcp_images.image_marker_parts(conversation)
    conversation = mcp_images.mark_last_user_turn(conversation, 1, ordinal = 0)
    ordered = mcp_images.pixels_in_marker_order(conversation, prior, payloads, "ATTACHMENT")

    owner = conversation[0]["content"]
    assert isinstance(owner, list) and any(
        part.get("type") == "image" for part in owner
    ), "the attachment's own marker was trimmed away"
    assert ordered[0] == "ATTACHMENT", ordered
    assert len(mcp_images.image_marker_parts(conversation)) == len(ordered)


def test_the_route_trims_replay_before_marking_the_attachment():
    import inspect

    from routes import inference

    body = inspect.getsource(inference.produce_openai_chat_completions)
    trim = body.index("trim_mcp_image_turns(\n                _sf_chat_messages")
    mark = body.index("_sf_chat_messages = mark_mcp_image_turn(")
    prior = body.index("_sf_prior_markers = mcp_image_marker_parts(_sf_chat_messages)")
    assert trim < prior < mark, (
        "trim, then snapshot history, then mark -- any other order binds the "
        "attachment to a replayed picture's marker"
    )


def test_a_live_result_leaves_room_for_the_pictures_the_caller_attached():
    """owned holds only what the loop appended, so the cap allowed the attachment plus eight tool
    images; a provider keeping the first eight in document order drops the newest result."""
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "compare with this"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + _png()}},
            ],
        }
    ]
    owned: list = []
    for _ in range(3):
        mcp_images.append_image_turn(
            conversation,
            [[{"data": _png(), "mimeType": "image/png"} for _ in range(4)]],
            per_result = True,
            owned = owned,
            # Only the external loop passes this; the GGUF loop is bound by context, not image count.
            reserve_caller_images = True,
        )

    total = sum(
        1
        for message in conversation
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image_url"
    )
    assert total <= mcp_images.MAX_TOTAL_MODEL_IMAGES, (
        f"{total} images in the conversation against a cap of "
        f"{mcp_images.MAX_TOTAL_MODEL_IMAGES}"
    )
    assert any(
        part.get("type") == "image_url" for part in conversation[0]["content"]
    ), "the attachment was trimmed to fit the tool's results"


def test_the_local_loop_keeps_its_own_allowance_beside_an_attachment():
    """Each loop reserves its own image allowance; reserving here would starve the tool results."""
    attachments = [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_png()}"}}
        for _ in range(6)
    ]
    conversation = [
        {"role": "user", "content": [{"type": "text", "text": "compare"}, *attachments]}
    ]
    owned: list = []
    for _ in range(3):
        mcp_images.append_image_turn(
            conversation,
            [[{"data": _png(), "mimeType": "image/png"} for _ in range(4)]],
            per_result = True,
            owned = owned,
        )

    assert len(owned) == mcp_images.MAX_TOTAL_MODEL_IMAGES
    survived = sum(
        1
        for part in attachments
        for message in conversation
        if isinstance(message.get("content"), list)
        for other in message["content"]
        if other is part
    )
    assert survived == len(attachments), "the loop's cap is still not the caller's"


def test_an_unnamed_tool_result_is_judged_by_the_call_that_made_it():
    """An unnamed tool result is judged by its originating call, not trusted as legacy MCP history."""
    for tool, promotes in (("read_file", False), ("mcp__shot__capture", True)):
        history = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_0",
                        "type": "function",
                        "function": {"name": tool, "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_0", "content": _envelope("[1]", _image())},
        ]

        out = promote_history(history, vision = True)
        parts = sum(
            1
            for message in out
            if isinstance(message.get("content"), list)
            for part in message["content"]
            if part.get("type") == "image_url"
        )
        assert bool(parts) is promotes, f"{tool}: promoted={bool(parts)}"
        assert mcp_images.SENTINEL not in _json.dumps(out)


def test_the_note_reports_what_the_tool_returned_not_what_admission_allowed():
    """Admission slices candidates before promotion sees them, so summing those made a 100-image
    result read as a handful; the note must describe the tool's result, not admission."""
    history = [
        {
            "role": "tool",
            "name": "mcp__s__shot",
            "content": _envelope("[100 images returned]", *[_image() for _ in range(100)]),
        }
    ]

    out = promote_history(history, vision = True)

    note = next(
        part["text"]
        for message in out
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "text"
    )
    assert "of 100)" in note, note


def test_the_caller_attachment_is_composited_on_the_way_to_the_worker():
    """Attachments are composited before the worker, since plain RGB conversion turns transparency black."""
    import base64 as _b64
    import io as _io

    from PIL import Image

    from routes.inference import _pil_to_png_b64

    image = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    image.putpixel((4, 4), (0, 0, 0, 255))

    out = Image.open(_io.BytesIO(_b64.b64decode(_pil_to_png_b64(image))))

    assert out.getpixel((0, 0)) == (255, 255, 255), "transparency flattened to black"
    assert out.getpixel((4, 4)) == (0, 0, 0), "the drawn pixel was lost"


def _call(call_id, name):
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"}}
        ],
    }


def test_repeated_call_ids_pair_each_result_with_its_own_call():
    """The backend restarts ids like call_0 every response, so a conversation-wide last-wins lookup
    let a later non-MCP call_0 rename an earlier MCP result, and the reverse."""
    history = [
        _call("call_0", "mcp__shot__capture"),
        {"role": "tool", "tool_call_id": "call_0", "content": _envelope("[1]", _image())},
        {"role": "assistant", "content": "a blue square"},
        _call("call_0", "read_file"),
        {"role": "tool", "tool_call_id": "call_0", "content": _envelope("[1]", _image())},
    ]

    names = mcp_images.resolve_tool_names(history)
    assert names == {1: "mcp__shot__capture", 4: "read_file"}, names

    out = promote_history(history, vision = True)
    promoted = sum(
        1
        for message in out
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "image_url"
    )
    assert promoted == 1, "exactly the MCP result's picture, not the client tool's"


def test_a_batch_with_a_later_text_result_does_not_say_the_tool_call_above():
    """pending stays open across a later image-free result of the same batch, so the
    image turn lands after it and 'the tool call above' named the wrong call."""
    history = [
        {"role": "tool", "name": "mcp__s__shot", "content": _envelope("[1]", _image())},
        {"role": "tool", "name": "mcp__s__list", "content": "three files"},
        {"role": "assistant", "content": "done"},
    ]

    out = promote_history(history, vision = True)

    note = next(
        part["text"]
        for message in out
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "text" and part["text"].startswith("Images returned by")
    )
    assert note.startswith(mcp_images.DETACHED_IMAGE_TURN_TEXT), note


def test_the_note_honours_a_returned_count_the_frontend_left_on_the_envelope():
    """The frontend bounds the envelope but records its starting length on the first entry."""
    images = [_image() for _ in range(2)]
    images[0]["returned"] = 100
    history = [{"role": "tool", "name": "mcp__s__shot", "content": _envelope("[100]", *images)}]

    out = promote_history(history, vision = True)

    note = next(
        part["text"]
        for message in out
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "text"
    )
    assert "of 100)" in note, note


def test_the_local_rebuild_names_an_unnamed_result_from_its_call():
    """_extract_content_parts drops tool_call_id and the calls, so the local path
    could not run the provenance gate on an unnamed result at all."""
    from models.inference import ChatMessage
    from routes.inference import _extract_content_parts

    messages = [
        ChatMessage(**_call("call_0", "read_file")),
        ChatMessage(role = "tool", tool_call_id = "call_0", content = _envelope("[1]", _image())),
    ]

    _, chat_messages, _ = _extract_content_parts(messages, keep_tool_images = True)

    tool = next(message for message in chat_messages if message["role"] == "tool")
    assert tool.get("name") == "read_file", tool


def test_admission_does_not_charge_an_envelope_a_non_mcp_call_produced():
    from routes.inference import _openai_llama_admission_messages_for_estimate

    history = [
        _call("call_0", "read_file"),
        {
            "role": "tool",
            "tool_call_id": "call_0",
            "content": _envelope("[4]", *[_image() for _ in range(4)]),
        },
    ]

    _, image_parts = _openai_llama_admission_messages_for_estimate(history)

    assert image_parts == 0, f"reserved {image_parts} embeddings generation never sends"


def test_the_monitor_prompt_never_retains_envelope_bytes():
    from routes.inference import _monitor_prompt_from_messages

    payload = _png()
    text = _monitor_prompt_from_messages(
        [
            {
                "role": "tool",
                "content": _envelope(
                    "[1 image returned]", {"data": payload, "mimeType": "image/png"}
                ),
            }
        ]
    )

    assert payload not in text
    assert mcp_images.SENTINEL not in text
    assert "[1 image returned]" in text


def test_eligibility_is_not_spent_on_results_a_non_mcp_call_produced():
    """Preselection read only the explicit name, so newer unnamed results correlated to non-MCP
    calls took the allowance and a genuine older MCP result got zero eligibility."""
    history = [
        _call("call_0", "mcp__shot__capture"),
        {
            "role": "tool",
            "tool_call_id": "call_0",
            "content": _envelope("[4]", *[_image() for _ in range(4)]),
        },
        _call("call_1", "read_file"),
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": _envelope("[4]", *[_image() for _ in range(4)]),
        },
        _call("call_2", "read_file"),
        {
            "role": "tool",
            "tool_call_id": "call_2",
            "content": _envelope("[4]", *[_image() for _ in range(4)]),
        },
    ]

    eligible = mcp_images.eligible_replay_images(history)

    assert 3 not in eligible and 5 not in eligible, eligible
    assert eligible.get(1) == 4, eligible


def test_a_detached_image_turn_is_synthetic_too():
    """A detached image turn is synthetic, so counting it as a user turn misplaces the marker."""
    detached = mcp_images.placeholder_turn(1, 1, mcp_images.DETACHED_IMAGE_TURN_TEXT)
    assert mcp_images.is_synthetic_image_turn(detached)

    conversation = [
        {"role": "user", "content": "first question"},
        detached,
        {"role": "user", "content": "the question with the picture"},
    ]
    topped = mcp_images.top_up_image_markers(conversation, 2, ordinal = 1)

    assert isinstance(topped[2]["content"], list), topped
    assert any(part.get("type") == "image" for part in topped[2]["content"])
    assert isinstance(topped[0]["content"], str), "the first question gained no marker"


def test_a_local_placeholder_turn_carries_one_picture():
    """Non-GGUF targets take one image per message; promotion must not build multi-image turns for them."""
    results = [[_image() for _ in range(4)], [_image() for _ in range(4)]]

    payloads = mcp_images.png_payloads_per_result(results)
    assert len(payloads) == mcp_images.LOCAL_MAX_IMAGES_PER_TURN == 1

    out, replay = promote_history_local_for_test(
        [
            {
                "role": "tool",
                "name": "mcp__s__shot",
                "content": _envelope("[4 images returned]", *results[0]),
            }
        ]
    )
    assert len(replay) == 1
    turn = next(m for m in out if isinstance(m.get("content"), list))
    assert sum(1 for p in turn["content"] if p.get("type") == "image") == 1
    note = next(p["text"] for p in turn["content"] if p.get("type") == "text")
    assert "(1 of 4)" in note, note


def promote_history_local_for_test(messages):
    return mcp_images.promote_history_local(messages, vision = True)


def test_a_named_non_mcp_result_between_the_images_and_their_turn_detaches_the_note():
    """The early continue for a named non-MCP result skipped the interruption flag, so
    the block landed after web_search or read_file still saying 'the tool call above'."""
    history = [
        {"role": "tool", "name": "mcp__s__shot", "content": _envelope("[1]", _image())},
        {"role": "tool", "name": "web_search", "content": "three results"},
        {"role": "assistant", "content": "done"},
    ]

    out = promote_history(history, vision = True)

    note = next(
        part["text"]
        for message in out
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "text" and part["text"].startswith("Images returned by")
    )
    assert note.startswith(mcp_images.DETACHED_IMAGE_TURN_TEXT), note


def test_the_external_loop_detaches_the_note_for_a_multi_result_batch():
    import inspect

    from core.inference import studio_tool_loop

    body = inspect.getsource(studio_tool_loop)
    assert "_lead = DETACHED_IMAGE_TURN_TEXT if len(tool_messages) != 1 else None" in body

    conversation: list = []
    owned: list = []
    studio_tool_loop._append_mcp_images_owned(
        conversation, [[_image()]], owned, mcp_images.DETACHED_IMAGE_TURN_TEXT
    )
    note = next(
        part["text"]
        for message in conversation
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "text"
    )
    assert note.startswith(mcp_images.DETACHED_IMAGE_TURN_TEXT)


def test_the_attachment_displaces_a_replay_marker_merged_into_its_turn():
    """A replayed picture merged into the attachment's turn is dropped, so non-GGUF gets one marker."""
    replay = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "and this?"}]}
    conversation = [{"role": "user", "content": "first"}, replay]
    prior = mcp_images.image_marker_parts(conversation)
    assert len(prior) == 1

    topped = mcp_images.top_up_image_markers(conversation, 2, ordinal = 1)

    turn = topped[1]["content"]
    assert sum(1 for p in turn if p.get("type") == "image") == 1, turn
    ordered = mcp_images.pixels_in_marker_order(topped, prior, ["REPLAY"], "ATTACHMENT")
    assert ordered == ["ATTACHMENT"], ordered


def test_pixels_follow_their_own_marker_not_a_queue():
    """A displaced marker's payload must vanish, not bind to the second replay marker."""
    a = {"type": "image"}
    b = {"type": "image"}
    conversation = [{"role": "user", "content": [b, {"type": "text", "text": "x"}]}]
    ordered = mcp_images.pixels_in_marker_order(conversation, [a, b], ["PA", "PB"], "NEW")
    assert ordered == ["PB"], ordered


def test_the_local_batch_shares_one_decode_attempt_budget():
    attempts: list = []
    original = mcp_images._png_data_url
    mcp_images._png_data_url = lambda data, as_taken = False: (attempts.append(data), None)[1]
    try:
        results = [
            [{"data": f"j{r}-{i}", "mimeType": "image/png"} for i in range(8)] for r in range(25)
        ]
        assert mcp_images.png_payloads_per_result(results) == []
    finally:
        mcp_images._png_data_url = original
    assert (
        len(attempts) <= mcp_images.LOCAL_MAX_IMAGES_PER_TURN + mcp_images.DECODE_FAILURE_ALLOWANCE
    ), len(attempts)


def test_the_dispatch_check_never_parses_the_envelope():
    """has_images json-loads the whole array, but async wrappers only need to know whether to leave
    the event loop; a 12 MB parse there stalls everything beside it."""
    import inspect

    from routes import inference

    assert mcp_images.mentions_images("x\n" + mcp_images.SENTINEL + "[not even json")
    assert not mcp_images.mentions_images("plain text")
    for fn in (
        inference._build_external_messages_async,
        inference._promote_local_mcp_images_async,
        inference._promote_mcp_history_images_async,
    ):
        src = inspect.getsource(fn)
        assert "_messages_mention_mcp_images(messages)" in src, fn.__name__
        assert "_messages_have_mcp_image_envelope(messages)" not in src, fn.__name__


def test_the_promotable_check_correlates_an_unnamed_result():
    """chat_count_tokens refuses a prompt it reads as carrying a promotable image. An
    unnamed result whose call was read_file is never promoted, so refusing on it
    turned away a countable text prompt."""
    from models.inference import ChatCompletionRequest
    from routes.inference import _request_has_promotable_mcp_images

    def _req(tool):
        return ChatCompletionRequest(
            model = "default",
            messages = [
                _call("call_0", tool),
                {"role": "tool", "tool_call_id": "call_0", "content": _envelope("[1]", _image())},
            ],
        )

    assert not _request_has_promotable_mcp_images(_req("read_file"))
    assert _request_has_promotable_mcp_images(_req("mcp__shot__capture"))


def test_the_server_tool_route_placement_also_displaces_a_merged_replay_marker():
    """mark_last_user_turn is the server-tool route's placement; it has to follow the
    same one-image rule as the top-up or that path keeps building two-image turns."""
    conversation = [
        {"role": "user", "content": "first"},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "and this?"}]},
    ]
    marked = mcp_images.mark_last_user_turn(conversation, 1, ordinal = 1)
    assert sum(1 for p in marked[1]["content"] if p.get("type") == "image") == 1, marked[1]


def _rounds(
    count: int,
    per_result: int,
    *,
    parallel: int = 1,
) -> list[dict]:
    history: list[dict] = [{"role": "user", "content": "start"}]
    for r in range(count):
        calls = [
            {
                "id": f"c{r}_{k}",
                "type": "function",
                "function": {"name": "mcp__s__shot", "arguments": "{}"},
            }
            for k in range(parallel)
        ]
        history.append({"role": "assistant", "content": "", "tool_calls": calls})
        for k in range(parallel):
            history.append(
                {
                    "role": "tool",
                    "tool_call_id": f"c{r}_{k}",
                    "content": _envelope(f"[{per_result}]", *[_image() for _ in range(per_result)]),
                }
            )
        history.append({"role": "assistant", "content": f"round {r}"})
    history.append({"role": "user", "content": "compare them"})
    return history


def _one_marker_per_turn(conversation: list) -> list[int]:
    counts = [
        sum(1 for part in message["content"] if part.get("type") == "image")
        for message in conversation
        if isinstance(message.get("content"), list)
    ]
    assert all(count <= 1 for count in counts), counts
    return counts


def test_local_replay_keeps_every_picture_the_live_loop_kept():
    """The live loop keeps one picture per round; budgeting four per result on a path sending one
    spent the allowance on the newest two rounds and replayed three of eight."""
    history = _rounds(8, 4)
    live = min(
        sum(
            len(mcp_images.png_payloads_per_result([[_image() for _ in range(4)]]))
            for _ in range(8)
        ),
        mcp_images.MAX_TOTAL_MODEL_IMAGES,
    )
    assert live == 8

    out, payloads = mcp_images.promote_history_local(history, vision = True)
    assert len(payloads) == live
    assert sum(_one_marker_per_turn(out)) == live

    eligible = mcp_images.eligible_replay_images(history, local = True)
    tool_positions = [i for i, m in enumerate(history) if m.get("role") == "tool"]
    assert all(eligible.get(i, 0) >= 1 for i in tool_positions), eligible
    # Part paths take four per result: two rounds fill the budget and a third uses the spare.
    parts = mcp_images.eligible_replay_images(history)
    assert sum(1 for n in parts.values() if n) == 3, parts


def test_local_replay_charges_a_parallel_batch_once():
    """A parallel batch is one turn with one picture, so it is charged once, not per result."""
    history = _rounds(8, 2, parallel = 3)
    out, payloads = mcp_images.promote_history_local(history, vision = True)
    assert len(payloads) == 8
    assert sum(_one_marker_per_turn(out)) == 8


def _client_tool_route(monkeypatch, messages, *, tools):
    import asyncio
    from types import SimpleNamespace

    import routes.inference as inf
    from core.inference.api_monitor import ApiMonitor
    from models.inference import ChatCompletionRequest, ChatMessage
    from state.tool_policy import reset_tool_policy

    class Request:
        state = SimpleNamespace()
        url = SimpleNamespace(path = "/v1/chat/completions")
        method = "POST"
        scope: dict = {}
        headers = {"X-Unsloth-Events": "1"}

        async def is_disconnected(self):
            return False

    class Backend:
        active_model_name = "vlm"

        def __init__(self):
            self.models = {
                "vlm": {
                    "chat_template_info": {
                        "template": "<tool_call> chatml",
                        "renders_image": True,
                    },
                    "context_length": 4096,
                    "is_vision": True,
                }
            }
            self.calls: list = []

        def generate_chat_response(
            self,
            *,
            messages,
            tools = None,
            stats_holder = None,
            **kwargs,
        ):
            self.calls.append({"messages": messages, "tools": tools, **kwargs})
            yield "ok"

        def reset_generation_state(self, caller_cancel_event = None):
            return None

        def resize_image(self, image):
            return image

    backend = Backend()
    reset_tool_policy()
    monkeypatch.setattr(inf, "api_monitor", ApiMonitor(max_entries = 8))
    monkeypatch.setattr(
        inf,
        "get_llama_cpp_backend",
        lambda: SimpleNamespace(
            is_loaded = False, supports_tools = False, is_vision = False, context_length = None
        ),
    )
    monkeypatch.setattr(inf, "get_inference_backend", lambda: backend)
    monkeypatch.setattr(
        inf, "_detect_safetensors_features", lambda *a, **k: {"supports_tools": True}
    )
    payload = ChatCompletionRequest(
        model = "default",
        stream = False,
        tools = tools,
        messages = [ChatMessage(**message) for message in messages],
    )

    async def run():
        return await inf.openai_chat_completions(payload, request = Request(), current_subject = "u")

    asyncio.run(run())
    assert len(backend.calls) == 1, backend.calls
    return backend.calls[0]


_LOOKUP = {
    "type": "function",
    "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}},
}


def _shot_round(r: int, *images: dict) -> list[dict]:
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": f"call_{r}",
                    "type": "function",
                    "function": {"name": "mcp__fs__read_media_file", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": f"call_{r}", "content": _envelope("[1]", *images)},
    ]


def _no_adjacent_user_turns(messages: list) -> None:
    roles = [message["role"] for message in messages]
    assert all(a != "user" or b != "user" for a, b in zip(roles, roles[1:])), roles


def test_the_client_tool_rebuild_keeps_one_picture_per_turn(monkeypatch):
    """Rebuilt client-tool history keeps one image marker per result at its own position, never two
    on the final user message, the shape the route refuses on non-GGUF targets."""
    call = _client_tool_route(
        monkeypatch,
        [
            {"role": "user", "content": "read a.png"},
            *_shot_round(0, _image()),
            {"role": "assistant", "content": "a is blue"},
            {"role": "user", "content": "now b.png"},
            *_shot_round(1, _image()),
            {"role": "assistant", "content": "b is red"},
            {"role": "user", "content": "compare them"},
        ],
        tools = [_LOOKUP],
    )
    assert len(call["images"]) == 2
    assert sum(_one_marker_per_turn(call["messages"])) == 2, call["messages"]
    _no_adjacent_user_turns(call["messages"])
    assert isinstance(call["messages"][-1]["content"], str), "the question carries no marker"
    assert call.get("image") is None


def test_the_client_tool_rebuild_leaves_the_attachment_to_the_backend(monkeypatch):
    """Client-tool rebuild adds no synthetic turn; the backend places the attachment's marker by ordinal."""
    attachment = f"data:image/png;base64,{_png()}"
    question = {
        "role": "user",
        "content": [
            {"type": "text", "text": "and this one?"},
            {"type": "image_url", "image_url": {"url": attachment}},
        ],
    }
    for history in (
        [
            {"role": "user", "content": "read a.png"},
            *_shot_round(0, _image()),
            {"role": "assistant", "content": "a is blue"},
            question,
        ],
        [{"role": "user", "content": "read a.png"}, *_shot_round(0, _image()), question],
    ):
        call = _client_tool_route(monkeypatch, history, tools = [_LOOKUP])
        assert len(call["images"]) == 1
        assert call.get("image") is not None
        assert call.get("image_ordinal") == 1
        _no_adjacent_user_turns(call["messages"])
        assert sum(_one_marker_per_turn(call["messages"])) == 1, call["messages"]


def test_a_gguf_replay_keeps_its_allowance_beside_the_attachment():
    """llama-server's limit is its context window, not an image cap; the live GGUF loop never
    reserved the attachment's slot, so replay must not lose a picture to it."""
    history = [{"role": "user", "content": "start"}]
    for r in range(mcp_images.MAX_TOTAL_MODEL_IMAGES):
        history += [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c{r}",
                        "type": "function",
                        "function": {"name": "mcp__s__shot", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": f"c{r}", "content": _envelope("[1]", _image())},
            {"role": "assistant", "content": f"round {r}"},
        ]
    history.append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "and this one?"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_png()}"}},
            ],
        }
    )

    def promoted_parts(out):
        parts = mcp_images._all_image_url_parts(out)
        return sum(1 for part in parts if part["image_url"]["url"].startswith("data:image/png"))

    limit = mcp_images.MAX_TOTAL_MODEL_IMAGES
    gguf = promote_history(history, vision = True)
    assert promoted_parts(gguf) == limit + 1
    provider = promote_history(history, vision = True, reserve_for_caller = True)
    assert promoted_parts(provider) == mcp_images.stepped_keep(limit, limit - 1) + 1


def test_a_legacy_attachment_displaces_a_merged_replay_marker():
    """With no ordinal (a top-level image has no part to locate) and a replay marker merged into the
    newest user turn, appending built two images; the attachment takes that turn."""
    conversation = [
        {"role": "user", "content": "read a.png"},
        {"role": "tool", "content": "[1 image returned]"},
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": "and this one?"}],
        },
    ]
    prior = mcp_images.image_marker_parts(conversation)
    topped = mcp_images.top_up_image_markers(conversation, 2, ordinal = None)

    markers = [part for part in topped[2]["content"] if part.get("type") == "image"]
    assert len(markers) == 1, topped[2]
    assert markers[0] is not prior[0], "the replay's marker was displaced, not kept"
    assert isinstance(topped[0]["content"], str)
    ordered = mcp_images.pixels_in_marker_order(topped, prior, ["REPLAY"], "ATTACHMENT")
    assert ordered == ["ATTACHMENT"]


def test_a_legacy_attachment_skips_a_synthetic_turn():
    """The newest user turn may be a replay placeholder, so attach to the real question."""
    conversation = [
        {"role": "user", "content": "the question"},
        {"role": "tool", "content": "[1 image returned]"},
        mcp_images.placeholder_turn(1, 1),
    ]
    topped = mcp_images.top_up_image_markers(conversation, 2, ordinal = None)
    assert isinstance(topped[0]["content"], list), topped
    assert sum(1 for part in topped[2]["content"] if part.get("type") == "image") == 1


def test_the_catalog_predicate_never_parses_the_envelope():
    """Dispatch predicate runs on the event loop: its substring form must never json-parse."""
    import routes.inference as inference_route
    from models.inference import ChatCompletionRequest, ChatMessage

    payload = ChatCompletionRequest(
        model = "default",
        messages = [
            ChatMessage(role = "user", content = "look"),
            ChatMessage(
                role = "tool",
                tool_call_id = "c0",
                name = "mcp__fs__shot",
                content = _envelope("[1]", _image()),
            ),
        ],
    )

    def boom(_content):
        raise AssertionError("parsed on the loop")

    original = inference_route.mcp_images_sentinel_in
    inference_route.mcp_images_sentinel_in = boom
    try:
        assert inference_route._request_has_promotable_mcp_images(payload, exact = False)
    finally:
        inference_route.mcp_images_sentinel_in = original
    assert inference_route._request_has_promotable_mcp_images(payload)


def test_the_client_tool_rebuild_decodes_each_picture_once(monkeypatch):
    """Each picture is decoded once per request, even though history is promoted on two paths."""
    decoded: list = []
    original = mcp_images._png_data_url

    def counting(data, as_taken = False):
        decoded.append(data[:16])
        return original(data, as_taken)

    monkeypatch.setattr(mcp_images, "_png_data_url", counting)
    call = _client_tool_route(
        monkeypatch,
        [
            {"role": "user", "content": "read a.png"},
            *_shot_round(0, _image(_png((8, 8)))),
            {"role": "assistant", "content": "a is blue"},
            {"role": "user", "content": "now b.png"},
            *_shot_round(1, _image(_png((9, 9)))),
            {"role": "assistant", "content": "b is red"},
            {"role": "user", "content": "compare them"},
        ],
        tools = [_LOOKUP],
    )
    assert len(call["images"]) == 2
    assert len(decoded) == 2, decoded


def test_the_local_loops_detach_the_note_for_a_multi_result_batch():
    """Same rule as the external loop: a batch of several results gets the wording
    that claims no adjacency, since "the tool call above" names whichever ran last."""
    import inspect

    from core.inference import llama_cpp, safetensors_agentic

    rule = (
        "lead = MCP_DETACHED_IMAGE_TURN_TEXT\n"
        "                        if _batch_results != 1\n"
        "                        else MCP_IMAGE_TURN_TEXT,"
    )
    assert rule in inspect.getsource(llama_cpp)
    assert rule.replace(
        "\n                        ", "\n                    "
    ) in inspect.getsource(safetensors_agentic)
    for module in (llama_cpp, safetensors_agentic):
        body = inspect.getsource(module)
        assert "batch_conversation_start = len(conversation)" in body
        assert "for m in conversation[batch_conversation_start:]" in body


def test_the_caller_reservation_is_taken_before_any_replay_decode(monkeypatch):
    """Eight attachments leave no room for replay; the eligibility budget must say so before any
    candidate is decoded, not decode eight rasters just for the trim to drop them."""
    decoded: list = []
    original = mcp_images._png_data_url

    def counting(data, as_taken = False):
        decoded.append(1)
        return original(data, as_taken)

    monkeypatch.setattr(mcp_images, "_png_data_url", counting)
    attachments = [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_png()}"}}
        for _ in range(mcp_images.MAX_TOTAL_MODEL_IMAGES)
    ]
    history = [
        {"role": "user", "content": [{"type": "text", "text": "these"}, *attachments]},
        {"role": "tool", "name": "mcp__s__shot", "content": _envelope("[1]", _image())},
        {"role": "tool", "name": "mcp__s__shot", "content": _envelope("[1]", _image())},
        {"role": "user", "content": "and the tool's?"},
    ]
    out = promote_history(history, vision = True, reserve_for_caller = True)
    assert decoded == [], "nothing to promote, so nothing to decode"
    assert len(mcp_images._all_image_url_parts(out)) == mcp_images.MAX_TOTAL_MODEL_IMAGES

    out = promote_history(history, vision = True)
    assert len(decoded) == 2, "a GGUF caller keeps the full allowance and decodes both"
    assert len(mcp_images._all_image_url_parts(out)) == mcp_images.MAX_TOTAL_MODEL_IMAGES + 2


def test_every_async_promotion_wrapper_hops_on_the_marker_alone():
    """Stripping parses the 12 MB array as promotion does, so the hop cannot depend on vision."""
    import inspect

    import routes.inference as inference_route

    for wrapper in (
        inference_route._promote_mcp_history_images_async,
        inference_route._promote_local_mcp_images_async,
        inference_route._build_external_messages_async,
    ):
        body = inspect.getsource(wrapper)
        assert "if _messages_mention_mcp_images(messages):" in body, wrapper.__name__
        assert "vision and _messages_mention" not in body, wrapper.__name__
        assert "promote and _messages_mention" not in body, wrapper.__name__
    count = inspect.getsource(inference_route.anthropic_count_tokens)
    assert "await asyncio.to_thread(_messages_have_promotable_mcp_images, openai_messages)" in count


def test_live_image_extraction_is_gated_on_the_target_reading_them():
    """mcp_images() json-loads the whole envelope; a text-only target discards the
    result, and the external loop runs on the event loop, so it parses in a thread."""
    import inspect

    import routes.inference as inference_route
    from core.inference import llama_cpp, safetensors_agentic, studio_tool_loop

    assert (
        "await asyncio.to_thread(completion.mcp_images) if run.supports_vision else []"
        in inspect.getsource(studio_tool_loop)
    )
    assert (
        'if mcp_images_mentioned_in(completion.result or "") and self.is_vision'
        in inspect.getsource(llama_cpp)
    )
    assert "completion.mcp_images() if images_sink is not None else []" in inspect.getsource(
        safetensors_agentic
    )
    count = inspect.getsource(inference_route.chat_count_tokens)
    assert "openai_messages = await _promote_mcp_history_images_async(" in count
    assert "openai_messages = promote_mcp_history_images(" not in count


def test_an_entry_with_an_unbounded_mime_type_is_not_an_image():
    """A token subtype has no length bound, and metadata is not where megabytes may
    hide from the byte budgets. Mirrors the frontend's MAX_MCP_IMAGE_MIME_CHARS."""
    long_mime = "image/" + "x" * mcp_images.MAX_MCP_IMAGE_MIME_CHARS
    text, images = split_images(_envelope("[2]", _image(mime = long_mime), _image()))
    assert len(images) == 2
    assert mcp_images.count_probably_decodable(images) == 1
    assert not mcp_images.probably_decodable(_image(mime = long_mime))
    assert len(mcp_images.png_payloads(images)) == 1, "not decoded either"


def test_the_monitor_prompt_never_parses_the_envelope(monkeypatch):
    """The monitor row is built on the event loop from the raw messages; cutting at
    the marker shows the same text as the parsed strip without json-loading 12 MB."""
    import routes.inference as inference_route

    content = _envelope("what the tool said", _image())
    assert mcp_images.text_before_envelope(content) == split_images(content)[0]

    def boom(_content):
        raise AssertionError("parsed on the loop")

    monkeypatch.setattr(inference_route, "split_mcp_images", boom)
    prompt = inference_route._monitor_prompt_from_messages(
        [{"role": "tool", "content": content}, {"role": "user", "content": "and?"}]
    )
    assert prompt == "tool: what the tool said\n\nuser: and?"


def test_the_gguf_admission_estimate_parses_off_the_loop():
    """reserve() binds a waiter to the running loop, so only the estimate can move off the loop;
    route reservations take the async form, which hops on the marker."""
    import inspect

    import routes.inference as inference_route

    routes_src = inspect.getsource(inference_route)
    assert "reservation, admission_config = _openai_llama_admission_reserve(" not in routes_src
    assert routes_src.count("await _openai_llama_admission_reserve_async(") >= 1
    assert routes_src.count("await _reserve_counted_gguf_chat(") == 5
    passthrough = inspect.getsource(inference_route._reserve_counted_gguf_passthrough)
    assert "await _reserve_counted_gguf_chat(" in passthrough
    counted = inspect.getsource(inference_route._reserve_counted_gguf_chat)
    assert "await asyncio.to_thread(" in counted
    assert "_count_gguf_admission_prompt" in counted
    wrapper = inspect.getsource(inference_route._openai_llama_admission_reserve_async)
    assert "await asyncio.to_thread(\n            _openai_llama_admission_estimate," in wrapper
    assert "_messages_mention_mcp_images(" in wrapper


def test_a_sixteen_bit_picture_is_scaled_not_clipped():
    """convert('RGB') on I;16 clips 0..65535 to 8 bits, so 16-bit imagery must be scaled."""
    from PIL import Image

    source = Image.new("I;16", (4, 4))
    source.putdata([30_000] * 16)
    flat = mcp_images.flattened_rgb(source)
    assert flat.mode == "RGB"
    value = flat.getpixel((0, 0))[0]
    assert 110 <= value <= 122, value

    buffer = io.BytesIO()
    source.save(buffer, format = "PNG")
    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    url = mcp_images._png_data_url(payload)
    assert url
    decoded = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert 110 <= decoded.getpixel((0, 0))[0] <= 122


def test_gguf_admission_charges_replay_beside_the_attachments():
    """The GGUF paths keep the full replay allowance beside the caller's pictures, so one
    attachment plus eight replayed pictures sends nine and must be charged nine."""
    import routes.inference as inference_route

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "this"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_png()}"}},
            ],
        },
    ]
    for r in range(9):
        messages.append(
            {
                "role": "tool",
                "name": "mcp__s__shot",
                "tool_call_id": f"c{r}",
                "content": _envelope("[1]", _image()),
            }
        )
    _estimate, image_parts = inference_route._openai_llama_admission_messages_for_estimate(
        messages, vision = True
    )
    assert image_parts == 1 + mcp_images.MAX_TOTAL_MODEL_IMAGES


def test_the_anthropic_server_tool_gate_reads_caller_attachments_only():
    """A promoted replay sets _has_image too; gating on it routed a follow-up away from
    the server tools it selected because an earlier tool had returned a picture."""
    import inspect

    import routes.inference as inference_route

    body = inspect.getsource(inference_route.anthropic_messages)
    assert "and not _anthropic_has_image\n" in body
    assert "supports_tools and not _has_image" not in body


def test_the_safetensors_loop_stamps_a_round_id_on_every_decision():
    """Replay batches consecutive results; cards need a shared round_id to stay consecutive."""
    import inspect

    from core.inference import safetensors_agentic

    body = inspect.getsource(safetensors_agentic)
    assert 'decision.provenance["round_id"] = iteration' in body


def test_a_merge_into_a_trailing_nudge_still_says_where_the_pictures_came_from():
    """A deferred nudge is a trailing user turn that pictures merge into, and strict templates
    reject two user turns in a row; the note names the source tool."""
    nudge = {"role": "user", "content": "Tool `lookup` is not available; continue."}

    conversation = [dict(nudge)]
    mcp_images.append_placeholder_turn(conversation, 1, 1)
    [merged] = conversation
    kinds = [part["type"] for part in merged["content"]]
    assert kinds == ["text", "image", "text"], kinds
    assert merged["content"][-1]["text"].startswith(mcp_images.IMAGE_TURN_TEXT)

    conversation = [dict(nudge)]
    mcp_images.append_image_turn(
        conversation, [[_image()]], per_result = True, lead = mcp_images.DETACHED_IMAGE_TURN_TEXT
    )
    [merged] = conversation
    kinds = [part["type"] for part in merged["content"]]
    assert kinds == ["text", "image_url", "text"], kinds
    assert merged["content"][-1]["text"].startswith(mcp_images.DETACHED_IMAGE_TURN_TEXT)


def test_a_replay_merged_into_the_question_still_says_where_the_pictures_came_from():
    """Replayed pictures merged into the question must name their source tool, not read as user-attached."""
    history = [
        {"role": "tool", "name": "mcp__s__shot", "content": _envelope("[1]", _image())},
        {"role": "tool", "name": "web_search", "content": "three results"},
        {"role": "user", "content": "what do you see?"},
    ]
    out, payloads = mcp_images.promote_history_local(history, vision = True)
    assert len(payloads) == 1
    question = out[-1]
    kinds = [part["type"] for part in question["content"]]
    assert kinds == ["image", "text", "text"], kinds
    assert question["content"][1]["text"].startswith(mcp_images.DETACHED_IMAGE_TURN_TEXT)
    assert question["content"][2]["text"] == "what do you see?"
    assert not mcp_images.is_synthetic_image_turn(question)

    out = promote_history(history, vision = True)
    question = out[-1]
    kinds = [part["type"] for part in question["content"]]
    assert kinds == ["image_url", "text", "text"], kinds
    assert question["content"][1]["text"].startswith(mcp_images.DETACHED_IMAGE_TURN_TEXT)
    assert not mcp_images.is_synthetic_image_turn(question)
    assert mcp_images.is_synthetic_image_turn(mcp_images.placeholder_turn(1, 1))


def test_a_camera_jpeg_is_shown_the_way_up_its_exif_says():
    """The coded raster of a portrait photo is landscape with orientation 6 in EXIF;
    re-encoding it as PNG without the transpose showed the model a sideways picture."""
    from PIL import Image

    source = Image.new("RGB", (8, 4), (10, 120, 200))
    exif = Image.Exif()
    exif[0x0112] = 6
    buffer = io.BytesIO()
    source.save(buffer, format = "JPEG", exif = exif.tobytes())
    url = mcp_images._png_data_url(base64.b64encode(buffer.getvalue()).decode("ascii"))
    assert url
    decoded = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert decoded.size == (4, 8), decoded.size


def test_the_content_part_extractor_keeps_marker_text_and_hops_the_split(monkeypatch):
    """An MCP tool's text can contain the marker line with no envelope, so the strip is the exact
    split; awaited callers use the async form, which hops when the marker is present."""
    import asyncio
    import inspect

    import routes.inference as inference_route
    from models.inference import ChatMessage

    docs = "the sentinel is\n" + mcp_images.SENTINEL + " followed by a JSON array"
    for name in ("mcp__fs__shot", "read_file"):
        _system, chat_messages, _image_b64 = inference_route._extract_content_parts(
            [
                ChatMessage(role = "user", content = "look"),
                ChatMessage(role = "tool", tool_call_id = "c1", name = name, content = docs),
            ]
        )
        tool = next(m for m in chat_messages if m.get("role") == "tool")
        assert tool["content"] == docs, name

    envelope = _envelope("what the tool said", _image())
    hops: list = []
    original = inference_route.asyncio.to_thread

    async def counting(fn, *args, **kwargs):
        hops.append(fn.__name__)
        return await original(fn, *args, **kwargs)

    monkeypatch.setattr(inference_route.asyncio, "to_thread", counting)
    _system, chat_messages, _image_b64 = asyncio.run(
        inference_route._extract_content_parts_async(
            [
                ChatMessage(role = "user", content = "look"),
                ChatMessage(role = "tool", tool_call_id = "c0", name = "mcp__fs__shot", content = envelope),
            ]
        )
    )
    assert hops == ["_extract_content_parts"], hops
    tool = next(m for m in chat_messages if m.get("role") == "tool")
    assert tool["content"] == "what the tool said"

    src = inspect.getsource(inference_route)
    for fn in ("_generate_audio", "_mlx_count_chat_tokens", "chat_count_tokens"):
        body = inspect.getsource(getattr(inference_route, fn))
        assert "await _extract_content_parts_async(" in body, fn
        assert "= _extract_content_parts(" not in body, fn
    chat = inspect.getsource(inference_route.produce_openai_chat_completions)
    assert chat.count("await _extract_content_parts_async(") == 2
    assert chat.count("keep_tool_images = True") == 4


def test_the_note_counts_only_the_tools_pictures_in_a_mixed_turn():
    """Caller attachments are not the tool's, so the note must read (3 of 4), not (8 of 9)."""
    attachments = [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,A{i}"}} for i in range(5)
    ]
    promoted = [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,T{i}"}} for i in range(4)
    ]
    turn = {
        "role": "user",
        "content": [
            *attachments,
            *promoted,
            {"type": "text", "text": mcp_images.IMAGE_TURN_TEXT},
            {"type": "text", "text": "what do you see?"},
        ],
    }
    conversation = [turn]
    mcp_images._drop_oldest_image_parts(conversation, 1, "image_url", only = list(promoted))
    parts = conversation[0]["content"]
    assert sum(1 for p in parts if p.get("type") == "image_url") == 8
    note = next(
        p["text"]
        for p in parts
        if p.get("type") == "text" and p["text"].startswith(mcp_images.IMAGE_TURN_TEXT)
    )
    assert note == f"{mcp_images.IMAGE_TURN_TEXT} (3 of 4)", note
    assert all(p in parts for p in attachments), "the attachments were not the ones dropped"


def _first_note(conversation: list) -> str:
    return next(
        part["text"]
        for message in conversation
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if part.get("type") == "text" and part["text"].startswith("Images returned by")
    )


def test_a_replay_batch_of_two_picture_results_is_detached():
    """Two parallel calls both returned pictures and share the turn; "the tool call
    above" would hand every picture to whichever ran last."""
    history = [
        {"role": "tool", "name": "mcp__s__a", "content": _envelope("[1]", _image())},
        {"role": "tool", "name": "mcp__s__b", "content": _envelope("[1]", _image())},
        {"role": "assistant", "content": "two shots"},
    ]
    assert _first_note(promote_history(history, vision = True)).startswith(
        mcp_images.DETACHED_IMAGE_TURN_TEXT
    )
    out, _payloads = mcp_images.promote_history_local(history, vision = True)
    assert _first_note(out).startswith(mcp_images.DETACHED_IMAGE_TURN_TEXT)


@pytest.mark.parametrize(
    "mark, count", [(mcp_images.top_up_image_markers, 2), (mcp_images.mark_last_user_turn, 1)]
)
def test_a_displaced_replay_marker_takes_its_note_with_it(mark, count):
    """A displaced replay marker takes its note with it, or the note claims the tool returned the
    caller's own picture."""
    question = {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": mcp_images.IMAGE_TURN_TEXT},
            {"type": "text", "text": "and this one?"},
        ],
    }
    for ordinal in (1, None):
        conversation = [{"role": "user", "content": "read a.png"}, dict(question)]
        prior = mcp_images.image_marker_parts(conversation)
        topped = mark(conversation, count, ordinal = ordinal)
        parts = topped[1]["content"]
        assert sum(1 for p in parts if p.get("type") == "image") == 1, parts
        texts = [p["text"] for p in parts if p.get("type") == "text"]
        assert texts == ["and this one?"], texts
        assert mcp_images.pixels_in_marker_order(topped, prior, ["REPLAY"], "ATTACHMENT") == [
            "ATTACHMENT"
        ]


def test_the_note_counts_a_result_the_allowance_left_nothing_of():
    """Three results of three on the marker path show one picture, so the note must say (1 of 9),
    not (1 of 6); a result with no admitted candidate still counts toward the batch."""
    history = [
        {
            "role": "tool",
            "name": "mcp__s__a",
            "content": _envelope("[3]", *[_image() for _ in range(3)]),
        },
        {
            "role": "tool",
            "name": "mcp__s__b",
            "content": _envelope("[3]", *[_image() for _ in range(3)]),
        },
        {
            "role": "tool",
            "name": "mcp__s__c",
            "content": _envelope("[3]", *[_image() for _ in range(3)]),
        },
        {"role": "assistant", "content": "three shots"},
    ]
    eligible = mcp_images.eligible_replay_images(history, local = True)
    assert min(eligible.values()) == 0, eligible
    out, payloads = mcp_images.promote_history_local(history, vision = True)
    assert len(payloads) == 1
    assert _first_note(out) == f"{mcp_images.DETACHED_IMAGE_TURN_TEXT} (1 of 9)"


def test_local_replay_cap_keeps_caller_pixels_with_their_markers():
    history = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "first"}]},
        {"role": "assistant", "content": "noted"},
    ]
    for index in range(MAX_MODEL_IMAGES * 3):
        history.extend(
            [
                {
                    "role": "tool",
                    "name": "mcp__test__image",
                    "content": _envelope(str(index), _image()),
                },
                {"role": "assistant", "content": "noted"},
            ]
        )
    history.append(
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "last"}]}
    )
    first, last = object(), object()

    messages, pixels = mcp_images.promote_history_local(
        history, vision = True, caller_images = [first, last]
    )

    assert len(pixels) == mcp_images.MAX_TOTAL_MODEL_IMAGES
    assert pixels[0] is first
    assert pixels[-1] is last
    assert len(mcp_images.image_marker_parts(messages)) == len(pixels)
    assert messages[0] is history[0]
    assert messages[-1] is history[-1]


def test_local_replay_does_not_add_a_second_image_to_an_attachment_turn():
    attachment = object()
    user = {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "compare"}]}
    history = [
        {"role": "tool", "name": "mcp__test__image", "content": _envelope("shot", _image())},
        user,
    ]

    messages, pixels = mcp_images.promote_history_local(
        history, vision = True, caller_images = [attachment]
    )

    assert pixels == [attachment]
    assert messages[-1] is user
    assert len(mcp_images.image_marker_parts(messages)) == 1


def _distinct_image(i: int) -> dict:
    return _image(_png(size = (8 + i, 8)))


def _screenshot_chain(
    calls: int,
    name: str = "computer",
    limit = mcp_images.MAX_TOTAL_MODEL_IMAGES,
):
    """The live GGUF loop over a chain of one-screenshot calls, and the history a follow-up replays."""
    conversation = [{"role": "user", "content": "do the task"}]
    history = [{"role": "user", "content": "do the task"}]
    owned: list = []
    prompts = []
    for i in range(calls):
        call = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": "{}"}}
            ],
        }
        image = _distinct_image(i)
        conversation += [call, {"role": "tool", "tool_call_id": f"c{i}", "content": "ok"}]
        history += [
            call,
            {"role": "tool", "tool_call_id": f"c{i}", "content": _envelope("ok", image)},
        ]
        mcp_images.append_image_turn(
            conversation, [[image]], per_result = True, owned = owned, limit = limit
        )
        prompts.append(json.loads(json.dumps(conversation)))
    return conversation, history, prompts


def _urls(conversation) -> list:
    return [part["image_url"]["url"] for part in mcp_images._all_image_url_parts(conversation)]


def test_stepped_keep_drops_a_step_at_a_time():
    keep = [mcp_images.stepped_keep(n, 8, 4) for n in range(0, 18)]
    assert keep == [0, 1, 2, 3, 4, 5, 6, 7, 8, 5, 6, 7, 8, 5, 6, 7, 8, 5]
    assert mcp_images.stepped_keep(5, 2, 4) == 2
    assert mcp_images.stepped_keep(5, 0) == 0


def test_a_screenshot_chain_stays_append_only_between_drops():
    """#18231: dropping the oldest picture per call shifted the prompt from the first image on,
    so llama-server re-prefilled the whole chain on every call past the cap."""
    _conversation, _history, prompts = _screenshot_chain(20)
    shifted = [
        index + 1
        for index in range(1, len(prompts))
        if prompts[index][: len(prompts[index - 1])] != prompts[index - 1]
    ]
    assert shifted == [9, 13, 17]
    assert all(len(_urls(prompt)) <= mcp_images.MAX_TOTAL_MODEL_IMAGES for prompt in prompts)


@pytest.mark.parametrize("calls", [3, 8, 9, 11, 12, 13, 16, 17, 23])
def test_a_follow_up_replays_the_pictures_the_loop_last_sent(calls):
    conversation, history, _prompts = _screenshot_chain(calls)
    history += [{"role": "assistant", "content": "done"}, {"role": "user", "content": "next"}]

    replay = promote_history(history, vision = True)

    assert _urls(replay) == _urls(conversation)


def test_a_frontend_bounded_replay_keeps_the_loop_cut():
    """The frontend uploads stepped_keep(total); recounting that must keep all of it."""
    limit = mcp_images.MAX_TOTAL_MODEL_IMAGES
    for total in range(0, 40):
        sent = mcp_images.stepped_keep(total, limit)
        assert mcp_images.stepped_keep(sent, limit) == sent, total


def test_a_parallel_batch_past_the_cap_replays_what_the_loop_admitted():
    """Replay must cap each parallel batch like the live loop, or a follow-up steps from an unheld count."""
    results = [[_distinct_image(3 * r + i) for i in range(3)] for r in range(3)]
    call = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": f"c{r}",
                "type": "function",
                "function": {"name": "mcp__s__shot", "arguments": "{}"},
            }
            for r in range(3)
        ],
    }
    conversation = [{"role": "user", "content": "go"}, call]
    history = [{"role": "user", "content": "go"}, call]
    for r, images in enumerate(results):
        conversation.append({"role": "tool", "tool_call_id": f"c{r}", "content": "[3]"})
        history.append(
            {"role": "tool", "tool_call_id": f"c{r}", "content": _envelope("[3]", *images)}
        )
    mcp_images.append_image_turn(conversation, results, per_result = True, owned = [])
    history += [{"role": "assistant", "content": "done"}, {"role": "user", "content": "next"}]

    assert mcp_images.replay_image_total(history) == mcp_images.MAX_TOTAL_MODEL_IMAGES
    assert _urls(promote_history(history, vision = True)) == _urls(conversation)


def test_a_full_history_replay_keeps_the_tail_of_a_partly_trimmed_result():
    """A trimmed middle result keeps its last picture live, so the replay keeps that one, not its first."""
    history = [{"role": "user", "content": "go"}]
    conversation = [{"role": "user", "content": "go"}]
    owned: list = []
    seen = 0
    for r, n in enumerate((1, 4, 8)):
        images = [_distinct_image(seen + i) for i in range(n)]
        seen += n
        call = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": f"c{r}",
                    "type": "function",
                    "function": {"name": "mcp__s__x", "arguments": "{}"},
                }
            ],
        }
        history += [
            call,
            {"role": "tool", "tool_call_id": f"c{r}", "content": _envelope("r", *images)},
        ]
        conversation += [call, {"role": "tool", "tool_call_id": f"c{r}", "content": "r"}]
        mcp_images.append_image_turn(conversation, [images], per_result = True, owned = owned)
    history += [{"role": "assistant", "content": "done"}, {"role": "user", "content": "next"}]

    assert _urls(promote_history(history, vision = True)) == _urls(conversation)


def test_a_plain_non_raster_does_not_shift_the_replay_cut():
    """Eight screenshots and then an SVG: the loop admits no picture for the SVG, so replay must not
    count it and step down to five."""
    svg = {
        "data": base64.b64encode(b"<svg xmlns='http://www.w3.org/2000/svg'/>").decode(),
        "mimeType": "image/svg+xml",
    }
    conversation, history, _prompts = _screenshot_chain(8)
    history += [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "svg",
                    "type": "function",
                    "function": {"name": "mcp__s__x", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "svg", "content": _envelope("icon", svg)},
        {"role": "user", "content": "next"},
    ]

    assert mcp_images.replay_image_total(history) == 8
    assert _urls(promote_history(history, vision = True)) == _urls(conversation)


def test_a_leading_svg_does_not_cost_a_raster_its_replay_slot():
    svg = {"data": base64.b64encode(b"<svg/>").decode(), "mimeType": "image/svg+xml"}
    history = [{"role": "user", "content": "go"}]
    conversation = [{"role": "user", "content": "go"}]
    owned: list = []
    for r, images in enumerate(
        (
            [svg] + [_distinct_image(i) for i in range(4)],
            [_distinct_image(10 + i) for i in range(8)],
        )
    ):
        call = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": f"c{r}",
                    "type": "function",
                    "function": {"name": "mcp__s__x", "arguments": "{}"},
                }
            ],
        }
        history += [
            call,
            {"role": "tool", "tool_call_id": f"c{r}", "content": _envelope("r", *images)},
        ]
        conversation += [call, {"role": "tool", "tool_call_id": f"c{r}", "content": "r"}]
        mcp_images.append_image_turn(conversation, [images], per_result = True, owned = owned)
    history += [{"role": "assistant", "content": "done"}, {"role": "user", "content": "next"}]

    assert _urls(promote_history(history, vision = True)) == _urls(conversation)


def test_a_compacting_chain_keeps_every_screenshot_append_only():
    """With compaction on the loop passes limit None: no picture is dropped, so every request
    extends the last one and the fit, not a picture count, makes room (#18231)."""
    _conversation, _history, prompts = _screenshot_chain(30, limit = None)
    assert all(
        prompts[index][: len(prompts[index - 1])] == prompts[index - 1]
        for index in range(1, len(prompts))
    )
    assert len(_urls(prompts[-1])) == 30


@pytest.mark.parametrize("calls", [3, 9, 30])
def test_an_uncapped_replay_restores_every_screenshot_the_loop_held(calls):
    conversation, history, _prompts = _screenshot_chain(calls, limit = None)
    history += [{"role": "assistant", "content": "done"}, {"role": "user", "content": "next"}]

    assert _urls(promote_history(history, vision = True, limit = None)) == _urls(conversation)


def test_a_repeated_picture_is_normalized_once(monkeypatch):
    monkeypatch.setattr(mcp_images, "_PNG_MEMO", __import__("collections").OrderedDict())
    monkeypatch.setattr(mcp_images, "_png_memo_chars", 0)
    calls = []
    real = mcp_images._normalized_png_data_url
    monkeypatch.setattr(
        mcp_images,
        "_normalized_png_data_url",
        lambda data, *rest: calls.append(1) or real(data, *rest),
    )
    data = _png(size = (12, 9))

    first = mcp_images._png_data_url(data)
    assert mcp_images._png_data_url(data) == first and first.startswith("data:image/png;base64,")
    assert len(calls) == 1
    assert mcp_images._png_data_url("not base64!") is None
    assert mcp_images._png_data_url("not base64!") is None
    assert len(calls) == 3, "a failure is not remembered"


def test_the_png_memo_keeps_as_taken_apart(monkeypatch):
    monkeypatch.setattr(mcp_images, "_PNG_MEMO", __import__("collections").OrderedDict())
    monkeypatch.setattr(mcp_images, "_png_memo_chars", 0)
    edge = mcp_images.MAX_IMAGE_EDGE + 200
    data = _png(size = (edge, 20))
    capped = mcp_images._png_data_url(data)
    taken = mcp_images._png_data_url(data, True)
    from PIL import Image

    def width(url):
        return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).size[0]

    assert width(capped) == mcp_images.MAX_IMAGE_EDGE and width(taken) == edge
    assert mcp_images._png_data_url(data) == capped


def test_the_png_memo_stays_within_its_budget(monkeypatch):
    monkeypatch.setattr(mcp_images, "_PNG_MEMO", __import__("collections").OrderedDict())
    monkeypatch.setattr(mcp_images, "_png_memo_chars", 0)
    monkeypatch.setattr(mcp_images, "_PNG_MEMO_MAX_CHARS", 600)
    for index in range(10):
        mcp_images._png_data_url(_png(size = (8 + index, 8)))
    assert mcp_images._png_memo_chars == sum(len(v) for v in mcp_images._PNG_MEMO.values())
    assert mcp_images._png_memo_chars <= 600
