# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""use_library_model swaps a downloaded image model in for one image and always puts the chat model back."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from core.inference import (
    chat_media_swap,
    generate_image_tool,
    gpu_arbiter,
    library_model_tool as tool,
    llama_keepwarm,
    media_auto_switch,
    media_chat_tools,
    media_model_index,
    media_switch_backends,
)
from core.inference.gpu_arbiter import DIFFUSION, VIDEO
from core.inference.media_model_index import IMAGE_TASK, VIDEO_TASK
from routes import inference
from utils import openai_auto_switch_settings as auto_switch
from utils.account_context import OWNER, AccountContext, run_as

ALICE = AccountContext("a" * 32, "alice")
PICK = media_model_index.MediaModelPick("org/image-model", "/models/org/image-model")
CHAT = ("/models/chat.gguf", "Q4_K_M", "org/chat-GGUF")
STATUS = {
    "loaded": True,
    "repo_id": "org/image-model",
    "family": "z-image",
    "workflows": ["txt2img"],
}


class Backend:
    def __init__(self, resident = False):
        self.resident = resident

    def status(self):
        return {"loaded": self.resident, "repo_id": "org/image-model" if self.resident else None}

    def loading_repo_ids(self):
        return []


@pytest.fixture
def server_loop(monkeypatch):
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target = loop.run_forever, daemon = True)
    thread.start()
    monkeypatch.setattr(media_chat_tools, "_server_loop", loop)
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)
    loop.close()


@pytest.fixture
def world(monkeypatch, server_loop, tmp_path):
    """A GGUF chat model loaded, one downloaded image model, nothing image resident."""
    state = SimpleNamespace(
        calls = [],
        backend = Backend(),
        chat = CHAT,
        generate_error = None,
        generate_block = None,
        restore_failure = None,
        fits_beside = False,
    )

    monkeypatch.setattr(
        media_auto_switch,
        "resolve_local_media_model",
        lambda name, task: PICK if name == "org/image-model" and task == IMAGE_TASK else None,
    )
    monkeypatch.setattr(
        media_model_index,
        "available_media_model_ids",
        lambda task: ["org/image-model"] if task == IMAGE_TASK else [],
    )
    monkeypatch.setattr(
        media_model_index, "satisfied_by", lambda status, name, pick: bool(status.get("loaded"))
    )
    monkeypatch.setattr(media_switch_backends, "backend_for", lambda owner: state.backend)
    monkeypatch.setattr(llama_keepwarm, "loaded_identity", lambda: state.chat)
    monkeypatch.setattr(llama_keepwarm, "launch_to_replay", lambda backend = None: {"kwargs": {}})
    monkeypatch.setattr(gpu_arbiter, "would_evict", lambda owner, **kw: not state.fits_beside)
    monkeypatch.setattr(
        media_chat_tools,
        "media_chat_status",
        lambda task: STATUS if state.backend.resident else None,
    )

    async def load_image(owner, name, pick, subject, deadline, abort, load_token):
        state.calls.append(("load", name, subject))
        state.chat = None if not state.fits_beside else state.chat
        state.backend.resident = True

    async def unload_image(swap, subject):
        state.calls.append(("unload",))
        state.backend.resident = False

    class Chat:
        def __init__(self, subject):
            pass

        async def snapshot(self, *, needs_vram):
            return SimpleNamespace(identity = state.chat) if state.chat else None

        async def is_resident(self, snap):
            return state.chat == snap.identity

        async def reload(self, snap, kv):
            state.calls.append(("restore", snap.identity))
            if state.restore_failure:
                raise HTTPException(status_code = 500, detail = state.restore_failure)
            state.chat = snap.identity

    async def generate(
        request,
        ticket,
        pinned_resident = None,
    ):
        state.calls.append(("generate", request.prompt))
        if state.generate_block is not None:
            while not ticket.cancelled():
                await asyncio.sleep(0.02)
            raise HTTPException(status_code = 409, detail = "Image generation was cancelled.")
        if state.generate_error is not None:
            raise state.generate_error
        return SimpleNamespace(
            images = [SimpleNamespace(id = "abcdef0123", width = 1024, height = 1024, seed = 7)]
        )

    async def no_row(name):
        return None

    async def no_llms():
        return ()

    monkeypatch.setattr(tool, "_catalog_row", no_row)
    monkeypatch.setattr(tool, "_downloaded_llms", no_llms)
    monkeypatch.setattr(tool, "_music_model", lambda name: None)
    monkeypatch.setattr(tool, "_decision_model", lambda name: None)
    monkeypatch.setattr(tool, "_speech_ids", lambda: ([], []))
    monkeypatch.setattr(tool, "_load_media", load_image)
    monkeypatch.setattr(tool, "_unload_media", unload_image)
    monkeypatch.setattr(tool, "_evict_chat_model", lambda: setattr(state, "chat", None))
    monkeypatch.setattr(chat_media_swap, "StudioChat", Chat)
    monkeypatch.setattr(inference, "_chat_model_resident", lambda **kw: bool(state.chat))
    monkeypatch.setattr(generate_image_tool, "_generate", generate)
    monkeypatch.setattr(
        generate_image_tool,
        "_save_to_workdir",
        lambda image, workdir, account: {"name": f"generated-image-{image.id[:8]}.png", "size": 3},
    )
    state.workdir = str(tmp_path / "work")
    return state


def _call(world, arguments, **kwargs):
    out = {}
    thread = threading.Thread(
        target = lambda: out.update(
            r = run_as(OWNER, tool.run_use_library_model, arguments, workdir = world.workdir, **kwargs)
        )
    )
    thread.start()
    thread.join(60)
    return out["r"]


def test_full_swap_unloads_chat_renders_and_puts_the_chat_model_back(world):
    result = _call(world, {"model": "org/image-model", "prompt": "a red fox"})
    assert result.startswith("Generated a 1024x1024 image with org/image-model (seed 7)")
    assert '__IMAGES__:["generated-image-abcdef01.png"]' in result
    assert [c[0] for c in world.calls] == ["load", "generate", "unload", "restore"]
    assert world.calls[-1] == ("restore", CHAT)
    assert world.chat == CHAT and not world.backend.resident


def test_a_resident_image_model_is_used_without_any_swap(world):
    world.backend.resident = True
    result = _call(world, {"model": "org/image-model", "prompt": "a red fox"})
    assert result.startswith("Generated a")
    assert [c[0] for c in world.calls] == ["generate"]
    assert world.backend.resident


def test_a_model_that_fits_beside_the_chat_is_unloaded_but_the_chat_is_untouched(world):
    world.fits_beside = True
    _call(world, {"model": "org/image-model", "prompt": "a red fox"})
    assert [c[0] for c in world.calls] == ["load", "generate", "unload"]
    assert world.chat == CHAT


def test_no_model_lists_the_downloaded_ones(world):
    result = _call(world, {"prompt": "a red fox"})
    assert result.startswith(
        "No model was given, so nothing was made. Downloaded image models: org/image-model."
    )
    assert world.calls == []


def test_an_unknown_model_is_refused_with_the_list(world):
    result = _call(world, {"model": "org/nope", "prompt": "a red fox"})
    assert result.startswith("Error: no downloaded model matches 'org/nope'.")
    assert "org/image-model" in result
    assert world.calls == []


def test_a_model_without_a_prompt_is_refused(world):
    assert _call(world, {"model": "org/image-model"}) == tool.ERR_NO_PROMPT


def test_a_failed_render_still_puts_the_chat_model_back(world):
    world.generate_error = HTTPException(status_code = 500, detail = "out of memory")
    result = _call(world, {"model": "org/image-model", "prompt": "a red fox"})
    assert result == "Error: out of memory"
    assert [c[0] for c in world.calls] == ["load", "generate", "unload", "restore"]
    assert world.chat == CHAT


def test_a_stop_mid_render_still_puts_the_chat_model_back(world):
    world.generate_block = True
    cancel = threading.Event()
    threading.Timer(0.3, cancel.set).start()
    result = _call(world, {"model": "org/image-model", "prompt": "a red fox"}, cancel_event = cancel)
    assert result == tool.ERR_STOPPED
    assert [c[0] for c in world.calls] == ["load", "generate", "unload", "restore"]
    assert world.chat == CHAT


def test_a_failed_restore_tells_the_model(world):
    world.restore_failure = "it did not come back up"
    result = _call(world, {"model": "org/image-model", "prompt": "a red fox"})
    assert result.startswith("Generated a")
    assert "The chat model could not be loaded back (it did not come back up)" in result
    assert "and loaded back" not in result


def test_a_decision_model_is_refused_while_a_chat_that_cannot_come_back_holds_the_gpu(
    world, monkeypatch
):
    from core.systemone import catalog, laya_runtime
    from routes import systemone

    seen = []

    async def decide(checkpoint, state, questions):
        if world.chat:
            raise _gpu_busy()
        seen.append("decide")
        return {}

    async def none(self, *, needs_vram):
        return None

    monkeypatch.setattr(chat_media_swap.StudioChat, "snapshot", none)
    monkeypatch.setattr(tool, "_decision_model", lambda name: "laya" if name == "laya" else None)
    monkeypatch.setattr(systemone, "_decide", decide)
    monkeypatch.setattr(systemone, "_require_enabled", lambda: None)
    monkeypatch.setattr(catalog, "resolve", lambda name: object())
    monkeypatch.setattr(laya_runtime, "unload", lambda **kw: seen.append("unload"))
    args = {"model": "laya", "prompt": "an email", "questions": {"urgent": {"type": "noul"}}}
    assert _call(world, {**args, "unload_chat_model": "false"}) == tool.ERR_KEEP_NO_FIT.format(
        model = "laya", kind = "model"
    )
    assert _call(world, {**args, "unload_chat_model": "auto"}) == tool.ERR_NOT_RESTORABLE
    assert seen == []


def _gpu_busy():
    """The decision runtime's refusal to load on a GPU another model holds."""
    return HTTPException(status_code = 409, detail = {"error_type": "gpu_busy", "message": "busy"})


def _select(enabled):
    payload = SimpleNamespace(enabled_tools = enabled, rag_scope = None, bypass_permissions = False)

    async def go():
        return await inference._select_request_tools(
            payload, tools_on = True, mcp_allowed = False, supports_vision = True
        )

    return {t["function"]["name"] for t in asyncio.run(go())}


def test_offered_only_to_the_owner_with_switch_model_by_request_on(monkeypatch):
    monkeypatch.setattr(inference, "_enabled_agent_skills", lambda: [])
    monkeypatch.setattr(inference, "_thread_has_conversation_archive", lambda _: False)
    monkeypatch.setattr(media_chat_tools, "media_chat_status", lambda task: None)
    monkeypatch.setattr(auto_switch, "get_media_auto_switch_enabled", lambda: False)
    assert "use_library_model" not in _select(["use_library_model"])
    monkeypatch.setattr(auto_switch, "get_media_auto_switch_enabled", lambda: True)
    assert "use_library_model" in _select(["use_library_model"])
    assert "use_library_model" not in _select(["web_search"])
    assert "use_library_model" not in run_as(ALICE, _select, ["use_library_model"])


@pytest.fixture
def modes(world, monkeypatch):
    """Records the Keep multiple models loaded mode each image load ran under."""
    from utils import multi_model_settings

    monkeypatch.setattr(multi_model_settings, "_read_mode", lambda: "setting")
    multi_model_settings.invalidate_multi_model_cache()
    seen = []
    load = tool._load_media

    async def load_image(owner, name, pick, subject, deadline, abort, load_token):
        seen.append(multi_model_settings.get_multi_model_mode())
        await load(owner, name, pick, subject, deadline, abort, load_token)

    monkeypatch.setattr(tool, "_load_media", load_image)
    yield seen
    multi_model_settings.invalidate_multi_model_cache()


@pytest.mark.parametrize(
    "value, mode",
    [
        ("true", "off"),
        (True, "off"),
        ("auto", "fit"),
        ("AUTO", "fit"),
        ("false", "always"),
        (False, "always"),
    ],
)
def test_unload_chat_model_runs_the_load_under_the_matching_mode(world, modes, value, mode):
    world.fits_beside = mode != "off"
    _call(world, {"model": "org/image-model", "prompt": "a fox", "unload_chat_model": value})
    assert modes == [mode]


def test_omitted_unload_chat_model_follows_the_setting(world, modes):
    _call(world, {"model": "org/image-model", "prompt": "a fox"})
    assert modes == ["setting"]


def test_the_override_ends_with_the_call(world, modes):
    from utils.multi_model_settings import get_multi_model_mode
    _call(world, {"model": "org/image-model", "prompt": "a fox", "unload_chat_model": "true"})
    assert get_multi_model_mode() == "setting"


def test_an_invalid_unload_chat_model_is_refused_before_anything_loads(world):
    result = _call(
        world, {"model": "org/image-model", "prompt": "a fox", "unload_chat_model": "maybe"}
    )
    assert result == tool.ERR_UNLOAD_ARG
    assert world.calls == []


def test_unload_true_says_the_chat_model_was_unloaded_and_put_back(world):
    result = _call(
        world, {"model": "org/image-model", "prompt": "a fox", "unload_chat_model": "true"}
    )
    assert "The chat model was unloaded for this image and loaded back." in result
    assert world.chat == CHAT


def test_keep_that_fits_leaves_the_chat_model_loaded_throughout(world):
    world.fits_beside = True
    result = _call(
        world, {"model": "org/image-model", "prompt": "a fox", "unload_chat_model": "false"}
    )
    assert "The chat model stayed loaded beside the image model." in result
    assert [c[0] for c in world.calls] == ["load", "generate", "unload"]
    assert world.chat == CHAT


def test_keep_that_does_not_fit_is_refused_and_loads_nothing(world):
    result = _call(
        world, {"model": "org/image-model", "prompt": "a fox", "unload_chat_model": "false"}
    )
    assert result.startswith("Error: 'org/image-model' does not fit beside the chat model")
    assert world.calls == []
    assert world.chat == CHAT and not world.backend.resident


def test_the_schema_offers_the_three_choices():
    prop = tool.use_library_model_schema()["function"]["parameters"]["properties"][
        "unload_chat_model"
    ]
    assert prop["enum"] == ["auto", "true", "false"]


def _preflight_world(monkeypatch):
    backend = Backend()
    monkeypatch.setattr(media_switch_backends, "backend_for", lambda owner: backend)
    monkeypatch.setattr(
        media_model_index, "satisfied_by", lambda status, name, pick: bool(status.get("loaded"))
    )
    monkeypatch.setattr(tool, "_LOAD_POLL_S", 0.01)
    return backend


def test_wait_outlasts_a_setup_still_in_preflight(monkeypatch):
    backend = _preflight_world(monkeypatch)

    async def scenario():
        lock = tool._switch_lock(DIFFUSION)
        await lock.acquire()

        async def setup():
            await asyncio.sleep(0.1)
            backend.resident = True
            lock.release()

        task = asyncio.ensure_future(setup())
        await tool._await_loaded(DIFFUSION, "org/image-model", PICK, 1e18, threading.Event())
        await task

    asyncio.run(scenario())
    assert backend.resident


def test_wait_reports_a_load_that_stopped(monkeypatch):
    _preflight_world(monkeypatch)
    with pytest.raises(RuntimeError, match = "stopped loading"):
        asyncio.run(tool._await_loaded(DIFFUSION, "org/image-model", PICK, 1e18, threading.Event()))


def test_a_slow_switch_is_waited_out(monkeypatch):
    from core.inference import media_auto_switch
    from core.inference.media_switch_errors import slow_switch

    seen = {}

    async def switch(name, *, owner, current_subject, openai_errors, load_token):
        raise slow_switch("image", openai_errors)

    async def wait(owner, name, pick, deadline, abort):
        seen["waited"] = True

    monkeypatch.setattr(media_auto_switch, "maybe_auto_switch_media_model", switch)
    monkeypatch.setattr(tool, "_await_loaded", wait)
    asyncio.run(
        tool._load_media(DIFFUSION, "org/image-model", PICK, "alice", 1e18, threading.Event(), "t")
    )
    assert seen == {"waited": True}


@pytest.mark.parametrize("ends", ["refused", "landed"])
def test_a_stop_cancels_a_media_load_the_switch_still_waits_for(monkeypatch, ends):
    abort, cancelled = threading.Event(), []

    async def switch(name, **kwargs):
        # The load registers late: the first cancel finds nothing.
        while len(cancelled) < 2:
            await asyncio.sleep(0.01)
        if ends == "refused":
            raise HTTPException(status_code = 503, detail = "cancelled")

    async def unload(owner, load_token, subject):
        cancelled.append((owner, load_token))

    monkeypatch.setattr(media_auto_switch, "maybe_auto_switch_media_model", switch)
    monkeypatch.setattr(tool, "_unload_named", unload)
    monkeypatch.setattr(tool, "_POLL_S", 0.02)
    threading.Timer(0.1, abort.set).start()

    async def run():
        load = tool._load_media(DIFFUSION, "org/image-model", PICK, "alice", 1e18, abort, "mine")
        await asyncio.wait_for(load, 10)

    asyncio.run(run())
    assert set(cancelled) == {(DIFFUSION, "mine")}


@pytest.mark.parametrize(
    "unload, expected", [("false", "does not fit beside"), (None, "set to Always")]
)
def test_always_refusal_names_the_argument_only_when_it_set_always(
    world, monkeypatch, unload, expected
):
    from core.inference.media_switch_errors import refuse

    async def refused(owner, name, pick, subject, deadline, abort, load_token):
        exc = refuse(
            "This model needs about 22.9 GB. Keep multiple models loaded is set to Always.",
            status_code = 409,
            openai_errors = True,
            code = "multi_model_always",
        )
        raise exc

    monkeypatch.setattr(tool, "_load_media", refused)
    world.fits_beside = True
    arguments = {"model": "org/image-model", "prompt": "a fox"}
    if unload is not None:
        arguments["unload_chat_model"] = unload
    assert expected in _call(world, arguments)


def test_no_model_and_no_prompt_is_a_plain_listing(world):
    assert _call(world, {}).startswith("Downloaded image models: org/image-model.")


def test_a_refused_switch_leaves_the_resident_image_model_loaded(world, monkeypatch):
    from core.inference.media_switch_errors import refuse

    class Other:
        resident = True

        def status(self):
            return {"loaded": True, "repo_id": "org/other-model"}

        def loading_repo_ids(self):
            return []

    world.backend = Other()
    world.fits_beside = True
    monkeypatch.setattr(
        media_model_index,
        "satisfied_by",
        lambda status, name, pick: status.get("repo_id") == "org/image-model",
    )

    async def refused(owner, name, pick, subject, deadline, abort, load_token):
        raise refuse("no room", status_code = 409, openai_errors = True, code = "multi_model_always")

    monkeypatch.setattr(tool, "_load_media", refused)
    result = _call(
        world, {"model": "org/image-model", "prompt": "a fox", "unload_chat_model": "false"}
    )
    assert "does not fit beside" in result


VPICK = media_model_index.MediaModelPick("org/video-model", "/models/org/video-model")


@pytest.fixture
def video(world, monkeypatch):
    """org/video-model downloaded as a video model; records the owner each load and unload used."""
    from core.inference import generate_video_tool

    state = SimpleNamespace(owners = [], render = None)
    monkeypatch.setattr(
        media_auto_switch,
        "resolve_local_media_model",
        lambda name, task: {
            ("org/image-model", IMAGE_TASK): PICK,
            ("org/video-model", VIDEO_TASK): VPICK,
        }.get((name, task)),
    )
    monkeypatch.setattr(
        media_model_index,
        "available_media_model_ids",
        lambda task: {IMAGE_TASK: ["org/image-model"], VIDEO_TASK: ["org/video-model"]}[task],
    )
    load, unload = tool._load_media, tool._unload_media

    async def load_media(owner, *args):
        state.owners.append(("load", owner))
        await load(owner, *args)

    async def unload_media(swap, subject):
        state.owners.append(("unload", swap.owner))
        await unload(swap, subject)

    def render(
        arguments,
        *,
        workdir,
        cancel_event = None,
        timeout = None,
        create_timeout = None,
        resident_model = None,
    ):
        state.resident_model = resident_model
        state.render = arguments
        state.create_timeout = (timeout, create_timeout)
        return (
            "Generated a video (5s, 832x480) saved as generated-video-abcd1234.mp4. Prompt: "
            + arguments["prompt"]
            + '\n__FILES__:[{"name": "generated-video-abcd1234.mp4", "size": 3}]'
        )

    monkeypatch.setattr(tool, "_load_media", load_media)
    monkeypatch.setattr(tool, "_unload_media", unload_media)
    monkeypatch.setattr(generate_video_tool, "run_generate_video", render)
    return state


def test_a_video_model_swaps_in_on_the_video_backend(world, video):
    result = _call(
        world, {"model": "org/video-model", "prompt": "waves at dusk", "seconds": 5, "seed": 3}
    )
    assert video.owners == [("load", VIDEO), ("unload", VIDEO)]
    assert video.render == {"prompt": "waves at dusk", "seconds": 5, "seed": 3}
    assert video.resident_model == "org/video-model"
    timeout, create_timeout = video.create_timeout
    assert timeout == create_timeout + tool._STOP_GRACE_S and create_timeout > 60
    text, files = result.split("\n__FILES__")
    assert text.startswith("Generated a video with org/video-model (5s, 832x480)")
    assert text.endswith("The chat model was unloaded for this video and loaded back.")
    assert "generated-video-abcd1234.mp4" in files
    assert world.chat == CHAT
    assert ("generate", "waves at dusk") not in world.calls


def test_a_video_model_honours_unload_chat_model_false(world, video):
    result = _call(
        world, {"model": "org/video-model", "prompt": "waves", "unload_chat_model": "false"}
    )
    assert result.startswith(tool.ERR_KEEP_NO_FIT.format(model = "org/video-model", kind = "video"))
    assert video.owners == []


def test_an_image_model_still_uses_the_image_backend(world, video):
    _call(world, {"model": "org/image-model", "prompt": "a fox"})
    assert video.owners == [("load", DIFFUSION), ("unload", DIFFUSION)]


def test_the_listing_shows_image_and_video_models(world, video):
    assert _call(world, {}) == (
        "Downloaded image models: org/image-model. Downloaded video models: org/video-model. "
        "Call use_library_model again with one as model."
    )


@pytest.mark.parametrize(
    "task, pick, error",
    [
        (
            IMAGE_TASK,
            media_model_index.MediaModelPick("unsloth/Qwen-Image-Edit-2511", "/models/edit"),
            tool.ERR_EDITS_ONLY,
        ),
        (
            VIDEO_TASK,
            media_model_index.MediaModelPick(
                "unsloth/MiniMax-H3-GGUF",
                "/models/h3",
                "ref2va/minimax_h3_ref2va-Q4_K_M.gguf",
                "gguf",
            ),
            tool.ERR_REFERENCES_ONLY,
        ),
    ],
)
def test_a_model_that_needs_an_image_or_clip_never_unloads_the_chat_model(
    world, video, monkeypatch, task, pick, error
):
    wanted, fallback = (pick.model_id, task), media_auto_switch.resolve_local_media_model
    ids = media_model_index.available_media_model_ids
    monkeypatch.setattr(
        media_auto_switch,
        "resolve_local_media_model",
        lambda name, task: pick if (name, task) == wanted else fallback(name, task),
    )
    monkeypatch.setattr(
        media_model_index,
        "available_media_model_ids",
        lambda listed: ids(listed) + ([pick.model_id] if listed == task else []),
    )
    listing = _call(world, {})
    assert "org/image-model" in listing and "org/video-model" in listing
    assert pick.model_id not in listing

    assert _call(world, {"model": pick.model_id, "prompt": "a fox"}) == error.format(
        model = pick.model_id
    )
    assert video.owners == [] and world.calls == []
    assert world.chat == CHAT


def _note_load(started = True):
    """What the load does when a request loads its model rather than finding it there."""
    if started and tool._LOADS.get() is not None:
        tool._LOADS.get().append("load")


@pytest.fixture
def llm(world, monkeypatch):
    """org/other-llm is a downloaded chat model; records loads, evictions and unloads."""
    from core.scheduled_tasks import scheduler
    from utils import multi_model_settings

    state = SimpleNamespace(calls = [], fits = True, loaded = set(), setting = "off", modes = [])

    async def row(name):
        return (
            SimpleNamespace(id = "org/other-llm", task = "text-generation")
            if name == "org/other-llm"
            else None
        )

    async def llms():
        return (("chat", ["org/other-llm"]),)

    async def complete(name, prompt, subject):
        mode = multi_model_settings.get_multi_model_mode()
        state.modes.append(mode)
        if mode == "always" and not state.fits:
            state.calls.append(("refused", name))
            return "Keep multiple models loaded is set to Always", True
        state.calls.append(("ask", name))
        _note_load(name not in state.loaded)
        state.loaded.add(name)
        return f"echo: {prompt}", False

    async def unload(name, subject):
        if name not in state.loaded:
            return
        state.calls.append(("unload", name))
        state.loaded.discard(name)

    def evict():
        state.calls.append(("evict",))
        world.chat = None
        state.loaded.clear()

    monkeypatch.setattr(tool, "_catalog_row", row)
    monkeypatch.setattr(tool, "_downloaded_llms", llms)
    monkeypatch.setattr(tool, "_complete_llm", complete)
    monkeypatch.setattr(tool, "_unload_llm", unload)
    monkeypatch.setattr(tool, "_evict_chat_model", evict)
    monkeypatch.setattr(scheduler, "_model_is_loaded", lambda name: name in state.loaded)
    monkeypatch.setattr(scheduler, "_primary_serves", lambda name: False)
    monkeypatch.setattr(
        inference, "_chat_model_resident", lambda **kw: bool(world.chat or state.loaded)
    )
    monkeypatch.setattr(multi_model_settings, "_read_mode", lambda: state.setting)
    multi_model_settings.invalidate_multi_model_cache()
    yield state
    multi_model_settings.invalidate_multi_model_cache()


def test_an_llm_with_unload_true_runs_after_the_chat_model_leaves(world, llm):
    result = _call(world, {"model": "org/other-llm", "prompt": "hi", "unload_chat_model": "true"})
    assert llm.calls == [
        ("evict",),
        ("ask", "org/other-llm"),
        ("evict",),
    ]
    assert llm.modes == ["off"]
    assert result.startswith("org/other-llm answered:\necho: hi")
    assert result.endswith(
        "The chat model was unloaded so org/other-llm could run, and loaded back."
    )
    assert world.chat == CHAT
    assert ("restore", CHAT) in world.calls


def test_an_llm_with_unload_false_runs_beside_the_chat_model(world, llm):
    result = _call(world, {"model": "org/other-llm", "prompt": "hi", "unload_chat_model": "false"})
    assert llm.calls == [("ask", "org/other-llm"), ("unload", "org/other-llm")]
    assert llm.modes == ["always"]
    assert result.endswith("org/other-llm ran beside the chat model, which stayed loaded.")
    assert world.chat == CHAT


def test_a_loaded_model_that_goes_before_the_request_is_never_loaded_by_it(world, llm, monkeypatch):
    """The request only borrows it; once it is gone, the call loads it as any other and cleans up."""
    from routes.inference import LOADED_MODELS_ONLY_SCOPE_KEY

    llm.loaded.add("org/other-llm")
    complete, loaded_only = tool._complete_llm, []

    async def goes(name, prompt, subject):
        only = bool(tool._switch_request("ask").scope.get(LOADED_MODELS_ONLY_SCOPE_KEY))
        loaded_only.append(only)
        if only:
            llm.loaded.discard(name)
            return "Error: Model not found", False
        return await complete(name, prompt, subject)

    monkeypatch.setattr(tool, "_complete_llm", goes)
    result = _call(world, {"model": "org/other-llm", "prompt": "hi", "unload_chat_model": "false"})
    assert loaded_only == [True, False]
    assert llm.modes == ["always"] and llm.calls[-1] == ("unload", "org/other-llm")
    assert "echo: hi" in result and world.chat == CHAT


@pytest.mark.parametrize("quant", ["Q4_K_M", None])
def test_a_model_named_with_its_quant_keeps_the_pin(world, llm, monkeypatch, quant):
    from core.inference import local_model_resolver

    monkeypatch.setattr(local_model_resolver, "local_gguf_pinned_variant", lambda name: quant)
    result = _call(world, {"model": "org/other-llm:q4_k_m", "prompt": "hi"})
    if quant:
        assert ("ask", "org/other-llm:Q4_K_M") in llm.calls
    else:
        assert result.startswith("Error: no downloaded model matches 'org/other-llm:q4_k_m'")


def test_an_llm_that_does_not_fit_is_refused_under_false(world, llm):
    llm.fits = False
    result = _call(world, {"model": "org/other-llm", "prompt": "hi", "unload_chat_model": "false"})
    assert result.startswith(tool.ERR_KEEP_NO_FIT.format(model = "org/other-llm", kind = "model"))
    assert ("evict",) not in llm.calls
    assert world.chat == CHAT


def test_auto_falls_back_to_unloading_when_the_llm_does_not_fit(world, llm):
    llm.fits = False
    result = _call(world, {"model": "org/other-llm", "prompt": "hi", "unload_chat_model": "auto"})
    assert llm.calls == [
        ("refused", "org/other-llm"),
        ("evict",),
        ("ask", "org/other-llm"),
        ("evict",),
    ]
    assert "loaded back" in result
    assert world.chat == CHAT


def test_a_refused_beside_load_does_not_leave_this_call_on_its_empty_slot(world, llm, monkeypatch):
    from core.inference import model_slots

    empty_slot = object()
    complete = tool._complete_llm

    async def routes_then_refuses(name, prompt, subject):
        model_slots.routed_slot.set(empty_slot)  # as _select_load_slot does for a beside load
        return await complete(name, prompt, subject)

    monkeypatch.setattr(tool, "_complete_llm", routes_then_refuses)
    monkeypatch.setattr(
        llama_keepwarm,
        "loaded_identity",
        lambda: None if model_slots.routed_slot.get() is empty_slot else world.chat,
    )
    llm.fits = False
    result = _call(world, {"model": "org/other-llm", "prompt": "hi", "unload_chat_model": "auto"})
    assert ("restore", CHAT) in world.calls
    assert "loaded back" in result
    assert world.chat == CHAT


def test_an_llm_swap_whose_put_back_fails_does_not_say_the_chat_model_is_back(world, llm):
    world.restore_failure = "it did not come back up"
    result = _call(world, {"model": "org/other-llm", "prompt": "hi", "unload_chat_model": "true"})
    assert "The chat model was unloaded so org/other-llm could run." in result
    assert "loaded back." not in result.replace("could not be loaded back", "")
    assert tool.ERR_RESTORE.format(detail = "it did not come back up") in result


def test_omitted_follows_the_setting_for_an_llm(world, llm):
    llm.setting = "fit"
    result = _call(world, {"model": "org/other-llm", "prompt": "hi"})
    assert llm.calls[0] == ("ask", "org/other-llm")
    assert "stayed loaded" in result


def test_an_llm_already_loaded_is_asked_without_a_swap(world, llm):
    llm.loaded.add("org/other-llm")
    result = _call(world, {"model": "org/other-llm", "prompt": "hi", "unload_chat_model": "true"})
    assert llm.calls == [("ask", "org/other-llm")]
    assert result == "org/other-llm answered:\necho: hi"


def test_the_listing_includes_chat_models(world, llm):
    assert _call(world, {}).startswith(
        "Downloaded chat models: org/other-llm. Downloaded image models"
    )


def test_a_tts_model_speaks_beside_the_chat_model_and_keeps_the_file_envelope_last(
    world, monkeypatch
):
    from core.scheduled_tasks import scheduler

    async def row(name):
        return SimpleNamespace(id = "org/tts", task = "text-to-speech")

    spoken = []

    async def speak(name, text, subject, workdir):
        spoken.append((name, text))
        _note_load()
        return (
            'Spoke the text with org/tts and saved it as a.wav.\n__FILES__:[{"name": "a.wav", "size": 1}]',
            False,
        )

    async def unload(name, subject):
        spoken.append(("unload", name))

    monkeypatch.setattr(tool, "_catalog_row", row)
    monkeypatch.setattr(tool, "_speak_tts", speak)
    monkeypatch.setattr(tool, "_unload_llm", unload)
    monkeypatch.setattr(scheduler, "_model_is_loaded", lambda name: False)
    result = _call(
        world, {"model": "org/tts", "prompt": "hello there", "unload_chat_model": "false"}
    )
    assert spoken == [("org/tts", "hello there"), ("unload", "org/tts")]
    body, files = result.split("\n__FILES__")
    assert body.endswith("org/tts ran beside the chat model, which stayed loaded.")
    assert "a.wav" in files


def _note_stt_load():
    """What the registry records before a load that found no model there."""
    from core.inference import stt_registry
    stt_registry.resident_before_load.get().append(None)


def test_an_stt_model_transcribes_an_audio_file_from_the_chat_and_is_unloaded(
    world, monkeypatch, tmp_path
):
    from core.inference import stt_registry

    async def transcribe(
        raw,
        model,
        language,
        fast,
        engine = None,
        request = None,
        **kwargs,
    ):
        _note_stt_load()
        loaded["model"] = model
        return {"text": f"heard {len(raw)} bytes"}

    loaded, unloaded = {}, []
    # Whisper is not a catalog row; it comes from the STT sidecars' list.
    monkeypatch.setattr(tool, "_speech_ids", lambda: ([], ["org/asr"]))
    monkeypatch.setattr(inference, "_transcribe_audio_result", transcribe)
    monkeypatch.setattr(tool, "_resident_stt", lambda engine: loaded.get("model"))
    monkeypatch.setattr(stt_registry, "unload", lambda engines, **kw: unloaded.append(kw))
    import os

    os.makedirs(world.workdir, exist_ok = True)
    with open(os.path.join(world.workdir, "clip.wav"), "wb") as f:
        f.write(b"12345")
    result = _call(world, {"model": "Org/ASR", "audio": "clip.wav"})
    assert result == "org/asr transcribed clip.wav:\nheard 5 bytes"
    assert unloaded == [{"wait": False, "expected_model": "org/asr"}]
    assert world.calls == []


def test_an_stt_model_another_request_loads_first_stays(world, monkeypatch):
    import os

    from core.inference import stt_registry

    sidecar = SimpleNamespace(loaded_model = None, load = lambda model, **kw: None)
    unloaded = []

    async def transcribe(raw, model, language, fast, engine, request):
        # Picked in Voice settings after this call looked, before its own load.
        sidecar.loaded_model = "tiny"
        await asyncio.to_thread(stt_registry.load, "tiny", "transformers")
        return {"text": "ok"}

    monkeypatch.setattr(tool, "_speech_ids", lambda: ([], ["unsloth/whisper-tiny"]))
    monkeypatch.setattr(inference, "_transcribe_audio_result", transcribe)
    monkeypatch.setattr(stt_registry, "sidecar_for", lambda engine: sidecar)
    monkeypatch.setattr(stt_registry, "_model_is_downloaded", lambda engine, model: False)
    monkeypatch.setattr(stt_registry, "unload", lambda engines, **kw: unloaded.append(kw))
    os.makedirs(world.workdir, exist_ok = True)
    with open(os.path.join(world.workdir, "clip.wav"), "wb") as f:
        f.write(b"1")
    assert _call(world, {"model": "unsloth/whisper-tiny", "audio": "clip.wav"}).endswith("ok")
    # The load itself releases the other engines.
    assert not [kw for kw in unloaded if kw.get("expected_model")]


def test_an_stt_model_refuses_a_path_outside_the_chat(world, monkeypatch):
    async def row(name):
        return SimpleNamespace(id = "org/asr", task = "automatic-speech-recognition")

    monkeypatch.setattr(tool, "_catalog_row", row)
    result = _call(world, {"model": "org/asr", "audio": "../../etc/passwd"})
    assert result == "Error: no audio file named '../../etc/passwd' in this chat."


def test_a_music_model_uses_the_chat_seat_and_returns_its_track(world, monkeypatch):
    from core.scheduled_tasks import scheduler

    made = []

    async def compose(name, prompt, arguments, subject, workdir):
        made.append((name, prompt, arguments.get("seconds")))
        return (
            'Made a track with org/music and saved it as t.wav.\n__FILES__:[{"name": "t.wav", "size": 1}]',
            False,
        )

    async def unload(name, subject):
        made.append(("unload", name))

    def evict():
        made.append(("evict",))
        world.chat = None

    monkeypatch.setattr(
        tool, "_music_model", lambda name: "org/music" if name == "org/music" else None
    )
    monkeypatch.setattr(tool, "_compose_music", compose)
    monkeypatch.setattr(tool, "_unload_llm", unload)
    monkeypatch.setattr(tool, "_evict_chat_model", evict)
    monkeypatch.setattr(scheduler, "_model_is_loaded", lambda name: False)
    result = _call(
        world,
        {"model": "org/music", "prompt": "lofi beat", "seconds": 20, "unload_chat_model": "true"},
    )
    assert made == [
        ("evict",),
        ("org/music", "lofi beat", 20),
    ]
    body, files = result.split("\n__FILES__")
    assert body.endswith("The chat model was unloaded so org/music could run, and loaded back.")
    assert world.chat == CHAT


def test_a_decision_model_unloads_the_chat_model_unless_told_to_keep_it(world, monkeypatch):
    from core.systemone import catalog, laya_runtime
    from routes import systemone

    seen = []

    async def decide(checkpoint, state, questions):
        if world.chat:
            raise _gpu_busy()
        seen.append((state, sorted(questions)))
        laya_runtime.started_loads.get().append(7)
        return {"urgent": {"p": 0.9}, "_backend": "x"}

    def evict():
        seen.append("evict")
        world.chat = None

    monkeypatch.setattr(tool, "_decision_model", lambda name: "laya" if name == "laya" else None)
    monkeypatch.setattr(tool, "_evict_chat_model", evict)
    monkeypatch.setattr(systemone, "_decide", decide)
    monkeypatch.setattr(systemone, "_require_enabled", lambda: None)
    monkeypatch.setattr(catalog, "resolve", lambda name: object())
    monkeypatch.setattr(laya_runtime, "unload", lambda **kw: seen.append("unload"))
    questions = {"urgent": {"type": "noul", "instructions": "Reply today?"}}

    kept = _call(
        world,
        {
            "model": "laya",
            "prompt": "an email",
            "questions": questions,
            "unload_chat_model": "false",
        },
    )
    assert kept == tool.ERR_KEEP_NO_FIT.format(model = "laya", kind = "model")
    assert seen == []

    result = _call(
        world,
        {
            "model": "laya",
            "prompt": "an email",
            "questions": questions,
            "unload_chat_model": "auto",
        },
    )
    assert seen == ["evict", ("an email", ["urgent"]), "unload"]
    assert result.startswith('laya decided:\n{"urgent": {"p": 0.9}}')
    assert "loaded back" in result
    assert world.chat == CHAT


@pytest.mark.parametrize("mode", ["false", "auto", "true"])
def test_a_decision_model_that_needs_no_gpu_runs_beside_the_chat_model(
    world, decision_runtime, mode
):
    from core.systemone import laya_runtime

    decision_runtime.gate.set()
    result = _call(world, {**DECISION, "unload_chat_model": mode})
    assert result.startswith("laya decided:")
    assert ("loaded back" in result) == (mode == "true")
    assert ("ran beside the chat model" in result) == (mode != "true")
    assert world.chat == CHAT and laya_runtime._loaded is None


def test_music_models_are_named_by_their_own_id_not_the_umbrella_repo(monkeypatch):
    from core.inference import audio_cpp_models

    umbrella = "audio-cpp/audio.cpp-gguf"
    models = [
        SimpleNamespace(id = f"{umbrella}/Stable-Audio-3-Small-Music-GGUF", repo_id = umbrella),
        SimpleNamespace(id = f"{umbrella}/ACE-Step1.5-GGUF", repo_id = umbrella),
    ]
    monkeypatch.setattr(audio_cpp_models, "downloaded_models", lambda task = None: models)
    assert tool._music_ids() == [m.id for m in models]
    assert tool._music_model(f"{umbrella}/ace-step1.5-gguf") == models[1].id
    assert tool._music_model(umbrella) is None


def test_a_music_run_asks_for_a_song_and_is_instrumental_without_lyrics(monkeypatch, tmp_path):
    seen = []

    async def run(req, request, subject):
        seen.append(req)
        return SimpleNamespace(clips = [])

    monkeypatch.setattr(inference, "_run_music_workflow", run)
    for lyrics in (None, "la la"):
        asyncio.run(
            tool._compose_music(
                "org/music",
                "lofi",
                {"seconds": 10, "lyrics": lyrics},
                "owner",
                str(tmp_path),
            )
        )
    assert [(r.mode, r.instrumental, r.lyrics) for r in seen] == [
        ("song", True, None),
        ("song", False, "la la"),
    ]


def test_questions_without_a_model_use_the_decision_model_from_settings(world, monkeypatch):
    from core.systemone import catalog, laya_runtime
    from routes import systemone

    seen = []

    async def decide(checkpoint, state, questions):
        seen.append(state)
        return {"urgent": {"p": 0.9}}

    monkeypatch.setattr(tool, "_decision_model", lambda name: "laya" if name == "laya" else None)
    monkeypatch.setattr(tool, "_evict_chat_model", lambda: setattr(world, "chat", None))
    monkeypatch.setattr(catalog, "default_checkpoint", lambda: SimpleNamespace(name = "laya"))
    monkeypatch.setattr(systemone, "_decide", decide)
    monkeypatch.setattr(systemone, "_require_enabled", lambda: None)
    monkeypatch.setattr(catalog, "resolve", lambda name: object())
    monkeypatch.setattr(laya_runtime, "unload", lambda: None)
    result = _call(
        world,
        {
            "prompt": "an email",
            "questions": {"urgent": {"type": "noul"}},
            "unload_chat_model": "true",
        },
    )
    assert result.startswith("laya decided:")
    assert seen == ["an email"]
    assert world.chat == CHAT


def test_fine_tuned_and_configured_local_decision_models_are_offered(monkeypatch):
    from core.systemone import catalog, laya_runtime
    from utils import systemone_settings

    tuned = catalog.Checkpoint("laya-ft:mine", "/outputs/mine", None, "")
    local = catalog.Checkpoint(catalog.LOCAL_NAME, "/models/laya", None, "")
    monkeypatch.setattr(systemone_settings, "get_enabled", lambda: True)
    monkeypatch.setattr(catalog, "fine_tunes", lambda: [tuned])
    monkeypatch.setattr(laya_runtime, "is_cached", lambda c: c.source.startswith("/"))
    monkeypatch.setattr(catalog, "default_checkpoint", lambda: local)
    assert tool._decision_ids() == ["laya-ft:mine", catalog.LOCAL_NAME]
    assert tool._settings_decision_model() == catalog.LOCAL_NAME
    monkeypatch.setattr(catalog, "default_checkpoint", lambda: tuned)
    assert tool._decision_ids() == ["laya-ft:mine"]
    assert tool._settings_decision_model() == "laya-ft:mine"
    monkeypatch.setattr(catalog, "default_checkpoint", lambda: catalog.Connection("p", "m"))
    assert tool._settings_decision_model() is None


def test_a_voice_that_only_clones_is_not_offered(monkeypatch):
    from core.inference import audio_cpp_models

    models = [
        SimpleNamespace(id = "org/clone-only", workflows = {"clone": None}),
        SimpleNamespace(id = "org/speaks", workflows = {"speak": None, "clone": None}),
    ]
    monkeypatch.setattr(audio_cpp_models, "downloaded_models", lambda task = None: models)
    monkeypatch.setattr(inference, "_stt_model_objects", lambda created: [])
    assert tool._speech_ids()[0] == ["org/speaks"]


def test_a_stop_reaches_a_non_media_model_call(world, monkeypatch):
    from core.inference import stt_registry

    saw = []

    async def transcribe(
        raw,
        model,
        language,
        fast,
        engine = None,
        request = None,
        **kwargs,
    ):
        event = request.scope["state"]["generation_cancel_event"]
        for _ in range(60):
            if event.is_set():
                break
            await asyncio.sleep(0.05)
        saw.append(event.is_set())
        return {"text": ""}

    monkeypatch.setattr(tool, "_speech_ids", lambda: ([], ["org/asr"]))
    monkeypatch.setattr(inference, "_transcribe_audio_result", transcribe)
    monkeypatch.setattr(tool, "_resident_stt", lambda engine: None)
    import os

    os.makedirs(world.workdir, exist_ok = True)
    with open(os.path.join(world.workdir, "clip.wav"), "wb") as f:
        f.write(b"1")
    cancel = threading.Event()
    threading.Timer(0.3, cancel.set).start()
    _call(world, {"model": "org/asr", "audio": "clip.wav"}, cancel_event = cancel)
    deadline = time.monotonic() + 5
    while not saw and time.monotonic() < deadline:
        time.sleep(0.05)
    assert saw == [True]


def test_the_stt_watcher_cancels_on_the_request_event_without_a_disconnect():
    stop = threading.Event()
    cancelled = []

    class Req:
        state = SimpleNamespace(generation_cancel_event = stop)

        async def is_disconnected(self):
            return False

    sidecar = SimpleNamespace(cancel_transcription = lambda event: cancelled.append(event))

    async def main():
        watcher = asyncio.create_task(
            inference._await_stt_disconnect_then_cancel(Req(), sidecar, "ev")
        )
        await asyncio.sleep(0.2)
        stop.set()
        await asyncio.wait_for(watcher, 2)

    asyncio.run(main())
    assert cancelled == ["ev"]


def test_tts_and_music_see_the_calls_stop_event(world, monkeypatch):
    from core.scheduled_tasks import scheduler

    saw = []

    async def speak(name, text, subject, workdir):
        event = inference._audio_run_event()
        for _ in range(60):
            if event.is_set():
                break
            await asyncio.sleep(0.05)
        saw.append(event.is_set())
        return "Spoke it.", False

    async def row(name):
        return SimpleNamespace(id = "org/tts", task = "text-to-speech")

    async def unload(name, subject):
        return None

    monkeypatch.setattr(tool, "_catalog_row", row)
    monkeypatch.setattr(tool, "_speak_tts", speak)
    monkeypatch.setattr(tool, "_unload_llm", unload)
    monkeypatch.setattr(scheduler, "_model_is_loaded", lambda name: False)
    cancel = threading.Event()
    threading.Timer(0.3, cancel.set).start()
    _call(
        world,
        {"model": "org/tts", "prompt": "hi", "unload_chat_model": "false"},
        cancel_event = cancel,
    )
    deadline = time.monotonic() + 5
    while not saw and time.monotonic() < deadline:
        time.sleep(0.05)
    assert saw == [True]


def test_stt_cleanup_leaves_a_model_another_transcription_loaded(world, monkeypatch):
    from core.inference import stt_registry

    resident, unloaded = {}, []

    async def transcribe(
        raw,
        model,
        language,
        fast,
        engine = None,
        request = None,
        **kwargs,
    ):
        _note_stt_load()
        resident["model"] = "base"  # a concurrent request swapped the sidecar to another model
        return {"text": "ok"}

    monkeypatch.setattr(tool, "_speech_ids", lambda: ([], ["unsloth/whisper-tiny"]))
    monkeypatch.setattr(inference, "_transcribe_audio_result", transcribe)
    monkeypatch.setattr(tool, "_resident_stt", lambda engine: resident.get("model"))
    monkeypatch.setattr(stt_registry, "unload", lambda engines, **kw: unloaded.append(kw))
    import os

    os.makedirs(world.workdir, exist_ok = True)
    with open(os.path.join(world.workdir, "clip.wav"), "wb") as f:
        f.write(b"1")
    _call(world, {"model": "unsloth/whisper-tiny", "audio": "clip.wav"})
    assert unloaded == []
    resident.clear()

    async def own(
        raw,
        model,
        language,
        fast,
        engine = None,
        request = None,
        **kwargs,
    ):
        _note_stt_load()
        resident["model"] = "tiny"
        return {"text": "ok"}

    monkeypatch.setattr(inference, "_transcribe_audio_result", own)
    _call(world, {"model": "unsloth/whisper-tiny", "audio": "clip.wav"})
    assert unloaded == [{"wait": False, "expected_model": "tiny"}]


def test_a_clip_still_rendering_at_the_deadline_is_reported_as_stopped(world, video, monkeypatch):
    from core.inference import generate_video_tool

    monkeypatch.setattr(
        generate_video_tool,
        "run_generate_video",
        lambda *a, **k: generate_video_tool.STILL_RENDERING_MSG,
    )
    result = _call(world, {"model": "org/video-model", "prompt": "waves"})
    assert result.startswith(tool.ERR_CLIP_LATE)
    assert video.owners == [("load", VIDEO), ("unload", VIDEO)]
    assert world.chat == CHAT


def test_two_chats_on_one_backend_take_turns_from_load_to_put_back(world, monkeypatch):
    render = tool._render_image

    async def slow(*args, **kwargs):
        world.calls.append(("render-start",))
        await asyncio.sleep(0.3)
        return await render(*args, **kwargs)

    monkeypatch.setattr(tool, "_render_image", slow)
    out = []
    first = threading.Thread(
        target = lambda: out.append(_call(world, {"model": "org/image-model", "prompt": "a"}))
    )
    first.start()
    time.sleep(0.1)
    out.append(_call(world, {"model": "org/image-model", "prompt": "b"}))
    first.join(10)
    kinds = [c[0] for c in world.calls]
    # The second call's load starts only after the first call put the chat model back.
    assert kinds.index("load", 1) > kinds.index("restore")
    assert all(r.startswith("Generated a") for r in out)
    assert world.chat == CHAT


def test_a_switch_that_did_not_load_the_model_renders_nothing(world, monkeypatch):
    async def no_switch(owner, name, pick, subject, deadline, abort, load_token):
        # Switch model by request was turned off after the tool was offered: the switch is a no-op.
        world.calls.append(("load", name, subject))

    monkeypatch.setattr(tool, "_load_media", no_switch)
    result = _call(world, {"model": "org/image-model", "prompt": "a red fox"})
    assert result.startswith(tool.ERR_NOT_SWITCHED.format(model = PICK.model_id, kind = "image"))
    assert "generate" not in [c[0] for c in world.calls]


def test_a_failed_llm_run_still_reports_a_failed_put_back(world, llm, monkeypatch):
    async def fails(name, prompt, subject):
        return "Error: out of memory", False

    monkeypatch.setattr(tool, "_complete_llm", fails)
    world.restore_failure = "it did not come back up"
    result = _call(world, {"model": "org/other-llm", "prompt": "hi", "unload_chat_model": "true"})
    assert result.startswith("Error: out of memory")
    assert result.count(tool.ERR_RESTORE.format(detail = "it did not come back up")) == 1


def test_a_failed_decision_still_reports_a_failed_put_back(world, monkeypatch):
    from core.systemone import catalog, laya_runtime
    from routes import systemone

    async def decide(checkpoint, state, questions):
        raise HTTPException(status_code = 500, detail = "decision crashed")

    monkeypatch.setattr(tool, "_decision_model", lambda name: "laya" if name == "laya" else None)
    monkeypatch.setattr(tool, "_evict_chat_model", lambda: setattr(world, "chat", None))
    monkeypatch.setattr(systemone, "_decide", decide)
    monkeypatch.setattr(systemone, "_require_enabled", lambda: None)
    monkeypatch.setattr(catalog, "resolve", lambda name: object())
    monkeypatch.setattr(laya_runtime, "unload", lambda: None)
    world.restore_failure = "it did not come back up"
    result = _call(
        world,
        {
            "model": "laya",
            "prompt": "an email",
            "questions": {"urgent": {"type": "noul", "instructions": "Reply today?"}},
            "unload_chat_model": "true",
        },
    )
    assert result.startswith("Error: decision crashed")
    assert result.count(tool.ERR_RESTORE.format(detail = "it did not come back up")) == 1


@pytest.mark.parametrize("kind", ["llm", "image", "decision"])
@pytest.mark.parametrize("why", ["other chat", "kept model"])
def test_a_swap_that_would_cut_a_chat_off_or_lose_a_kept_model_is_refused(
    world, llm, monkeypatch, kind, why
):
    from core.inference import model_slots
    from core.inference.chat_media_swap import ERR_BUSY
    from core.systemone import catalog
    from routes import systemone
    from state import active_generations

    monkeypatch.setattr(tool, "_decision_model", lambda name: name if name == "laya" else None)
    monkeypatch.setattr(systemone, "_require_enabled", lambda: None)
    monkeypatch.setattr(catalog, "resolve", lambda name: object())
    if why == "other chat":
        monkeypatch.setattr(active_generations, "count", lambda *a, **kw: 2)
    else:
        monkeypatch.setattr(model_slots, "slots", [SimpleNamespace(generations = set())])
    arguments = {
        "llm": {"model": "org/other-llm"},
        "image": {"model": "org/image-model"},
        "decision": {"model": "laya", "questions": {"urgent": {"type": "noul"}}},
    }[kind]
    result = _call(world, {**arguments, "prompt": "hi", "unload_chat_model": "true"})
    assert result == (ERR_BUSY if why == "other chat" else tool.ERR_KEPT_MODELS)
    assert world.chat == CHAT and llm.calls == []
    assert world.calls == []


@pytest.mark.parametrize("ends", [True, False])
def test_a_request_let_in_but_not_generating_yet_holds_off_the_swap(world, llm, monkeypatch, ends):
    """A chat still fetching its remote image has no generation entry, only its in-flight count."""
    from core.inference import llama_keepwarm
    from core.inference.chat_media_swap import ERR_BUSY
    from state.active_generations import ActiveGeneration

    own = threading.Event()
    # The calling chat's own request and the other one.
    monkeypatch.setattr(llama_keepwarm, "_inflight", 2)
    monkeypatch.setattr(llama_keepwarm, "_pending", 3)
    monkeypatch.setattr(tool, "_POLL_S", 0.02)
    monkeypatch.setattr(tool, "_ADMITTED_WAIT_S", 5.0 if ends else 0.1)
    timer = threading.Timer(0.3, lambda: setattr(llama_keepwarm, "_inflight", 1))
    arguments = {"model": "org/other-llm", "prompt": "hi", "unload_chat_model": "true"}
    if ends:
        timer.start()
    with ActiveGeneration(own):
        started = time.monotonic()
        result = _call(world, arguments, cancel_event = own)
    if ends:
        assert time.monotonic() - started >= 0.3
        assert llm.calls and result != ERR_BUSY
    else:
        assert result == ERR_BUSY and llm.calls == []
    assert world.chat == CHAT


@pytest.mark.parametrize("external, counted", [(False, 1), (True, 0)])
def test_the_calling_chat_is_not_counted_as_another_request(monkeypatch, external, counted):
    from core.inference import llama_keepwarm
    from state.active_generations import ActiveGeneration

    own = threading.Event()

    async def admitted():
        tool._OWN_CHAT.set(own)
        return tool._admitted_requests()

    with ActiveGeneration(own, external = external):
        monkeypatch.setattr(llama_keepwarm, "_inflight", counted)
        assert asyncio.run(admitted()) == 0
        monkeypatch.setattr(llama_keepwarm, "_inflight", counted + 1)
        assert asyncio.run(admitted()) == 1


@pytest.mark.parametrize("policy", ["default", "forced"])
def test_the_other_model_gets_no_tools_when_the_server_turns_them_on(monkeypatch, policy):
    """`unsloth studio` turns tools on for requests that name none, and --enable-tools for every request."""
    from fastapi.responses import JSONResponse

    from core.inference.tools import ALL_TOOLS
    from state import tool_policy

    sent = []

    async def answers(payload, request, subject, **kwargs):
        sent.append(payload)
        return JSONResponse({"choices": [{"message": {"content": "hi"}}]})

    monkeypatch.setattr(inference, "produce_openai_chat_completions", answers)
    monkeypatch.setattr(tool, "_switch_request", lambda label: SimpleNamespace(scope = {}))
    try:
        if policy == "forced":
            tool_policy.set_tool_policy(True)
        else:
            tool_policy.set_tool_policy_default(True)
        assert asyncio.run(tool._complete_llm("org/other-llm", "hi", OWNER.username)) == (
            "hi",
            False,
        )
        assert ALL_TOOLS and sent[0].tool_choice == "none"
        assert (
            asyncio.run(
                inference._select_request_tools(
                    sent[0],
                    tools_on = inference._effective_enable_tools(sent[0]),
                    mcp_allowed = False,
                )
            )
            == []
        )
    finally:
        tool_policy.reset_tool_policy()


def test_a_crashed_llm_run_leaves_the_seat_to_the_chat_model(world, llm, monkeypatch):
    async def crashes(name, prompt, subject):
        llm.loaded.add(name)
        raise RuntimeError("bad reply")

    monkeypatch.setattr(tool, "_complete_llm", crashes)
    result = _call(world, {"model": "org/other-llm", "prompt": "hi", "unload_chat_model": "true"})
    assert result == "Error: use_library_model failed: bad reply"
    assert llm.calls == [("evict",), ("evict",)]
    assert world.chat == CHAT


def test_two_calls_on_one_llm_take_turns_through_the_unload(world, llm, monkeypatch):
    complete = tool._complete_llm

    async def slow(name, prompt, subject):
        reply = await complete(name, prompt, subject)
        await asyncio.sleep(0.3)
        return reply

    monkeypatch.setattr(tool, "_complete_llm", slow)
    args = {"model": "org/other-llm", "prompt": "hi", "unload_chat_model": "false"}
    first = threading.Thread(target = lambda: _call(world, args))
    first.start()
    time.sleep(0.1)
    _call(world, args)
    first.join(10)
    assert llm.calls == [("ask", "org/other-llm"), ("unload", "org/other-llm")] * 2


def test_a_key_that_may_not_unload_the_chat_model_is_not_offered_the_tool(monkeypatch):
    from dataclasses import replace

    monkeypatch.setattr(auto_switch, "get_media_auto_switch_enabled", lambda: True)
    api = replace(OWNER, via_api_key = True)
    assert run_as(OWNER, tool.offers_use_library_model)
    assert run_as(replace(api, key_id = 1), tool.offers_use_library_model)
    for held_back in (
        api,
        replace(api, key_id = 1, load_policy = "never"),
        replace(api, key_id = 1, load_policy = "beside_only"),
    ):
        assert not run_as(held_back, tool.offers_use_library_model)


def test_a_chat_that_starts_while_the_swap_waits_on_the_gates_is_not_cut_off(
    world, llm, monkeypatch
):
    from core.inference.chat_media_swap import ERR_BUSY
    from state import active_generations

    active = {"n": 1}
    monkeypatch.setattr(active_generations, "count", lambda *a, **kw: active["n"])
    out = {}
    args = {"model": "org/other-llm", "prompt": "hi", "unload_chat_model": "true"}
    with llama_keepwarm._lifecycle_lock:
        call = threading.Thread(target = lambda: out.update(r = _call(world, args)))
        call.start()
        time.sleep(0.3)
        assert llm.calls == []
        active["n"] = 2
    call.join(10)
    assert out["r"] == ERR_BUSY
    assert llm.calls == [] and world.chat == CHAT


def test_the_render_is_pinned_to_the_model_that_was_checked(world, monkeypatch):
    pinned = []
    generate = generate_image_tool._generate

    async def records(
        request,
        ticket,
        pinned_resident = None,
    ):
        pinned.append(pinned_resident)
        return await generate(request, ticket)

    monkeypatch.setattr(generate_image_tool, "_generate", records)
    _call(world, {"model": "org/image-model", "prompt": "a fox"})
    assert pinned == [inference._resident_load(STATUS)]


@pytest.mark.parametrize("owner, slot", [(DIFFUSION, "diffusion"), (VIDEO, "video")])
@pytest.mark.parametrize("replaced", [False, True])
def test_the_put_back_unloads_only_the_load_this_call_started(monkeypatch, owner, slot, replaced):
    from core.inference import diffusion_engine_router, media_load_ids, video as video_module

    class Engine:
        _load_token = 0
        _state = None
        unloaded = 0

        def loading_repo_ids(self):
            return ()

        def status(self):
            return {"loaded": self._state is not None, "repo_id": "org/image-model"}

        @property
        def is_loaded(self):
            return self._state is not None

        def unload(
            self,
            only_if = None,
            **_,
        ):
            if only_if is not None and not only_if():
                return None
            self.unloaded += 1
            self._state = None
            return self.status()

        def load(self, token):
            prior = media_load_ids.admitting(slot, self, token)
            self._load_token += 1
            media_load_ids.admitted(slot, self, token, prior)
            self._state = SimpleNamespace()

    engine = Engine()
    monkeypatch.setattr(diffusion_engine_router, "get_active_diffusion_engine", lambda: engine)
    monkeypatch.setattr(video_module, "get_video_backend", lambda: engine)
    media_load_ids._reset_for_tests()
    try:
        engine.load("mine")
        if replaced:
            engine.load("another request")
        with contextlib.suppress(ValueError):  # the fake is no real status for the response model
            swap = tool._Swap()
            swap.owner, swap.load_token = owner, "mine"
            asyncio.run(tool._unload_media(swap, "alice"))
        assert engine.unloaded == (0 if replaced else 1)
    finally:
        media_load_ids._reset_for_tests()


def test_a_failed_put_back_after_speech_keeps_the_file_envelope_readable(world, llm, monkeypatch):
    import json

    async def speaks(name, prompt, subject):
        return 'Error-free clip.\n__FILES__:[{"name": "a.wav", "size": 1}]', False

    monkeypatch.setattr(tool, "_complete_llm", speaks)
    world.restore_failure = "it did not come back up"
    result = _call(world, {"model": "org/other-llm", "prompt": "hi", "unload_chat_model": "true"})
    text, files = result.split("\n__FILES__:")
    assert json.loads(files) == [{"name": "a.wav", "size": 1}]
    assert tool.ERR_RESTORE.format(detail = "it did not come back up") in text


@pytest.mark.parametrize(
    "size, read, error", [(0, 0, "Audio is empty."), (100, 9, "Audio is too large.")]
)
def test_a_refused_audio_file_is_not_read_whole_and_unloads_nothing(
    world, monkeypatch, size, read, error
):
    import os

    from core.inference import stt_registry

    sidecar, unloaded, sizes = SimpleNamespace(loaded_model = None), [], []
    real = inference._transcribe_audio_result

    async def transcribe(raw, *args, **kwargs):
        sizes.append(len(raw))
        sidecar.loaded_model = "tiny"  # picked in Voice settings meanwhile
        return await real(raw, *args, **kwargs)

    monkeypatch.setattr(tool, "_speech_ids", lambda: ([], ["unsloth/whisper-tiny"]))
    monkeypatch.setattr(inference, "_transcribe_audio_result", transcribe)
    monkeypatch.setattr(inference, "_MAX_AUDIO_RAW_BYTES", 8)
    monkeypatch.setattr(stt_registry, "sidecar_for", lambda engine: sidecar)
    monkeypatch.setattr(stt_registry, "unload", lambda engines, **kw: unloaded.append(kw))
    os.makedirs(world.workdir, exist_ok = True)
    with open(os.path.join(world.workdir, "clip.wav"), "wb") as f:
        f.write(b"1" * size)
    result = _call(world, {"model": "unsloth/whisper-tiny", "audio": "clip.wav"})
    assert result == "Error: " + error
    assert sizes == [read]
    assert unloaded == []


def test_a_native_stt_model_runs_and_unloads_on_its_own_engine(world, monkeypatch):
    import os

    from core.inference import stt_registry

    used, unloaded, resident = [], [], {"transformers": "tiny"}

    async def transcribe(
        raw,
        model,
        language,
        fast,
        engine = None,
        **kwargs,
    ):
        used.append(engine)
        _note_stt_load()
        resident[engine] = model
        return {"text": "ok"}

    monkeypatch.setattr(tool, "_speech_ids", lambda: ([], ["qwen3-asr-0.6b"]))
    monkeypatch.setattr(inference, "_transcribe_audio_result", transcribe)
    monkeypatch.setattr(
        stt_registry, "sidecar_for", lambda e: SimpleNamespace(loaded_model = resident.get(e))
    )
    monkeypatch.setattr(
        stt_registry, "unload", lambda engines, **kw: unloaded.append((engines, kw))
    )
    os.makedirs(world.workdir, exist_ok = True)
    with open(os.path.join(world.workdir, "clip.wav"), "wb") as f:
        f.write(b"1")
    result = _call(world, {"model": "qwen3-asr-0.6b", "audio": "clip.wav"})
    assert result.endswith("ok") and used == ["mtmd"]
    assert unloaded == [(["mtmd"], {"wait": False, "expected_model": "qwen3-asr-0.6b"})]


def test_two_transcriptions_take_turns_through_cleanup(world, monkeypatch):
    import os

    from core.inference import stt_registry

    resident, events = {}, []

    async def transcribe(
        raw,
        model,
        language,
        fast,
        engine = None,
        request = None,
        **kwargs,
    ):
        events.append("start")
        _note_stt_load()
        resident["model"] = "tiny"
        await asyncio.sleep(0.3)
        events.append("end")
        return {"text": "ok"}

    def unload(engines, **kw):
        events.append("unload")
        resident.clear()

    monkeypatch.setattr(tool, "_speech_ids", lambda: ([], ["unsloth/whisper-tiny"]))
    monkeypatch.setattr(inference, "_transcribe_audio_result", transcribe)
    monkeypatch.setattr(tool, "_resident_stt", lambda engine: resident.get("model"))
    monkeypatch.setattr(stt_registry, "unload", unload)
    os.makedirs(world.workdir, exist_ok = True)
    with open(os.path.join(world.workdir, "clip.wav"), "wb") as f:
        f.write(b"1")
    args = {"model": "unsloth/whisper-tiny", "audio": "clip.wav"}
    first = threading.Thread(target = lambda: _call(world, args))
    first.start()
    time.sleep(0.1)
    _call(world, args)
    first.join(10)
    # Each call loads, transcribes and unloads before the next one starts, so neither leaves it resident.
    assert events == ["start", "end", "unload", "start", "end", "unload"]
    assert resident == {}


def test_the_put_back_reloads_chat_under_the_saved_multi_model_mode(world, monkeypatch):
    from utils import multi_model_settings

    seen = []

    async def reload(self, snap, kv):
        seen.append(multi_model_settings.get_multi_model_mode())

    monkeypatch.setattr(multi_model_settings, "_read_mode", lambda: "fit")
    multi_model_settings.invalidate_multi_model_cache()
    monkeypatch.setattr(chat_media_swap.StudioChat, "reload", reload)
    try:
        _call(world, {"model": "org/image-model", "prompt": "a fox", "unload_chat_model": "true"})
    finally:
        multi_model_settings.invalidate_multi_model_cache()
    assert seen == ["fit"]


def test_a_call_stopped_while_another_holds_the_backend_ends_at_once():
    ran = []

    async def run():
        ran.append(1)
        return "ran"

    async def scenario():
        lock = tool._call_lock("test-stop")
        await lock.acquire()
        abort = threading.Event()
        end = time.monotonic() + 60
        stopped = asyncio.ensure_future(tool._locked("test-stop", "image", end, abort, run))
        queued = asyncio.ensure_future(
            tool._locked("test-stop", "image", end, threading.Event(), run)
        )
        await asyncio.sleep(0.05)
        abort.set()
        assert await asyncio.wait_for(stopped, 5) == tool.ERR_STOPPED
        # The owner keeps the lock, and the next call still gets its turn.
        assert lock.locked() and ran == []
        lock.release()
        assert await asyncio.wait_for(queued, 5) == "ran"
        assert not lock.locked()

    asyncio.run(scenario())


def test_a_call_that_waits_past_its_deadline_does_not_take_the_backend():
    async def scenario():
        lock = tool._call_lock("test-late")
        await lock.acquire()
        result = await tool._locked(
            "test-late", "image", time.monotonic() + 0.05, threading.Event(), None
        )
        assert result == tool.ERR_BUSY.format(kind = "image")
        lock.release()
        await asyncio.sleep(0)
        assert not lock.locked()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "family, expected",
    [("controlfoley", ("sfx", False, None)), ("heartmula", ("song", False, "la la"))],
)
def test_a_music_run_uses_a_mode_the_model_has(monkeypatch, tmp_path, family, expected):
    from core.inference import audio_cpp_models

    seen = []

    async def run(req, request, subject):
        seen.append(req)
        return SimpleNamespace(clips = [])

    model = SimpleNamespace(id = "org/audio", music = audio_cpp_models.MUSIC_SPECS[family])
    monkeypatch.setattr(audio_cpp_models, "downloaded_models", lambda task = None: [model])
    monkeypatch.setattr(inference, "_run_music_workflow", run)
    asyncio.run(
        tool._compose_music("org/audio", "rain", {"lyrics": "la la"}, "owner", str(tmp_path))
    )
    assert [(r.mode, r.instrumental, r.lyrics) for r in seen] == [expected]


def test_a_chat_model_that_cannot_be_loaded_back_is_not_swapped_out(world, llm, monkeypatch):
    # An NPU model, a leased path, a Transformers model another account loaded.
    async def none(self, *, needs_vram):
        return None

    monkeypatch.setattr(chat_media_swap.StudioChat, "snapshot", none)
    result = _call(world, {"model": "org/other-llm", "prompt": "hi", "unload_chat_model": "true"})
    assert result == tool.ERR_NOT_RESTORABLE
    assert llm.calls == []


@pytest.mark.parametrize("held", ["_load_lock", "_lifecycle_lock"])
def test_a_stop_while_waiting_on_the_load_gates_keeps_the_chat_model(world, llm, held):
    cancel = threading.Event()
    gate = getattr(llama_keepwarm, held)
    gate.acquire()
    timer = threading.Timer(0.3, cancel.set)
    timer.start()
    try:
        started = time.monotonic()
        result = _call(
            world,
            {"model": "org/other-llm", "prompt": "hi", "unload_chat_model": "true"},
            cancel_event = cancel,
        )
        assert time.monotonic() - started < 10
    finally:
        gate.release()
    assert result == tool.ERR_STOPPED
    assert llm.calls == [] and world.chat == CHAT


@pytest.fixture
def decision_runtime(monkeypatch):
    """The real decision runtime over a fake loader; ``gate`` holds a load, ``started`` lists them."""
    from core.systemone import catalog, laya_runtime
    from routes import systemone

    state = SimpleNamespace(
        gate = threading.Event(),
        started = [],
        checkpoints = {n: SimpleNamespace(name = n, layout = "laya") for n in ("laya", "other")},
    )

    def load(checkpoint, unloads):
        state.started.append(checkpoint.name)
        state.gate.wait(60)
        with laya_runtime._state_lock:
            if laya_runtime._unloads == unloads:
                laya_runtime._agent, laya_runtime._loaded = object(), checkpoint
            laya_runtime._loading = None

    async def decide(checkpoint, prompt, questions):
        def run():
            try:
                laya_runtime._agent_for(checkpoint, 0.05)
            except laya_runtime.Unavailable as exc:
                raise systemone._error(exc.status, exc.error_type, exc.message) from None
            return {"urgent": {"p": 0.9}}

        return await asyncio.to_thread(run)

    for name in ("_agent", "_loaded", "_loading", "_loader", "_failure"):
        monkeypatch.setattr(laya_runtime, name, None)
    monkeypatch.setattr(laya_runtime, "_load", load)
    monkeypatch.setattr(laya_runtime, "_close", lambda agent: None)
    monkeypatch.setattr(laya_runtime, "_release_memory", lambda: None)
    monkeypatch.setattr(laya_runtime, "_misplaced", lambda: False)
    monkeypatch.setattr(laya_runtime, "_clef_blocked_by_training", lambda c: None)
    monkeypatch.setattr(laya_runtime, "_wants_gpu", lambda c: False)
    monkeypatch.setattr(laya_runtime, "_torch_gpu", lambda c: False)
    monkeypatch.setattr(laya_runtime, "_hub_download_active", lambda c: False)
    monkeypatch.setattr(tool, "_decision_model", lambda name: "laya" if name == "laya" else None)
    monkeypatch.setattr(systemone, "_decide", decide)
    monkeypatch.setattr(systemone, "_require_enabled", lambda: None)
    monkeypatch.setattr(catalog, "resolve", lambda name: state.checkpoints[name])
    yield state
    state.gate.set()


DECISION = {
    "model": "laya",
    "prompt": "an email",
    "questions": {"urgent": {"type": "noul", "instructions": "Reply today?"}},
}


def test_a_refused_decision_leaves_another_requests_load_alone(world, decision_runtime):
    from core.systemone import laya_runtime

    world.chat = None
    loader = laya_runtime._ensure_loading(decision_runtime.checkpoints["other"])
    result = _call(world, DECISION)
    assert result == "Error: other is loading"
    decision_runtime.gate.set()
    loader.join(10)
    assert laya_runtime._loaded.name == "other"


def test_a_decision_model_resident_before_the_call_stays(world, decision_runtime):
    from core.systemone import laya_runtime

    world.chat = None
    decision_runtime.gate.set()
    laya_runtime._ensure_loading(decision_runtime.checkpoints["laya"]).join(10)
    assert _call(world, DECISION).startswith("laya decided:")
    assert laya_runtime._loaded.name == "laya"


def test_a_slow_decision_load_is_waited_out_and_unloaded_after(world, decision_runtime):
    from core.systemone import laya_runtime

    world.chat = None
    threading.Timer(0.8, decision_runtime.gate.set).start()
    assert _call(world, DECISION).startswith("laya decided:")
    assert decision_runtime.started == ["laya"]
    assert laya_runtime._loaded is None


def test_a_native_music_model_gets_the_lyrics_and_the_description(monkeypatch, tmp_path):
    seen = []

    async def generate(text, payload, request, subject, **kwargs):
        seen.append((text, payload.audio_instructions, payload.max_tokens, kwargs))
        return b"wav", 44100, "MiniMaxAI/MiniMax-Music3", "minimax_music3"

    monkeypatch.setattr(inference, "_generate_tts_wav", generate)
    monkeypatch.setattr(inference, "_persist_tts_clip", lambda *a, **kw: None)
    result, refused = asyncio.run(
        tool._speak_tts(
            "MiniMaxAI/MiniMax-Music3",
            "slow jazz",
            "owner",
            str(tmp_path),
            {"lyrics": "la la", "seconds": 20},
        )
    )
    assert seen[0][:3] == ("la la", "slow jazz", 500)
    assert seen[0][3]["speech_api_default_max_tokens"] is False
    assert not refused and result.startswith("Made a track with") and "generated-music-" in result


def test_a_voice_that_requires_a_description_gets_the_default_one(monkeypatch, tmp_path):
    from core.inference import audio_cpp_models

    seen = {}

    async def generate(text, payload, request, subject, requested_model, **kwargs):
        seen[requested_model] = payload.audio_instructions
        return b"wav", 24000, requested_model, "audiocpp_tts"

    models = [
        SimpleNamespace(id = "org/maya1", required_inputs = ("instruct",)),
        SimpleNamespace(id = "org/kokoro", required_inputs = ()),
    ]
    monkeypatch.setattr(audio_cpp_models, "downloaded_models", lambda task = None: models)
    monkeypatch.setattr(inference, "_generate_tts_wav", generate)
    monkeypatch.setattr(inference, "_persist_tts_clip", lambda *a, **kw: None)
    for model in models:
        asyncio.run(tool._speak_tts(model.id, "hello", "owner", str(tmp_path)))
    assert seen == {"org/maya1": audio_cpp_models.DEFAULT_VOICE_DESCRIPTION, "org/kokoro": None}


@pytest.mark.parametrize("lyrics", [None, "la la"])
def test_a_native_music_model_is_not_run_as_speech(world, monkeypatch, lyrics):
    seen = []

    async def row(name):
        return SimpleNamespace(id = name, task = "text-to-speech", path = None)

    async def speak(
        name,
        text,
        subject,
        workdir,
        song = None,
    ):
        seen.append(song and song["lyrics"])
        return "Made a track", False

    async def on_seat(arguments, model, swap, run):
        return (await run())[0]

    monkeypatch.setattr(tool, "_catalog_row", row)
    monkeypatch.setattr(tool, "_speak_tts", speak)
    monkeypatch.setattr(tool, "_on_chat_seat", on_seat)
    model = "MiniMaxAI/MiniMax-Music3"
    result = _call(world, {"model": model, "prompt": "slow jazz", "lyrics": lyrics})
    if lyrics is None:
        assert result == tool.ERR_NEEDS_LYRICS.format(model = model) and seen == []
    else:
        assert result == "Made a track" and seen == ["la la"]


def test_another_chat_is_seen_after_the_caller_unregisters():
    from state.active_generations import ActiveGeneration

    own = threading.Event()

    async def others(own_chat):
        tool._OWN_CHAT.set(own_chat)
        return tool._other_chats()

    with ActiveGeneration(own):
        own_chat = tool._own_chat(own)
        assert own_chat is own
    with ActiveGeneration(threading.Event()):
        assert asyncio.run(others(own_chat)) == 1
    # A caller registered under an event this call cannot see still counts as one.
    assert tool._own_chat(threading.Event()) is None


def test_a_retired_flux3_copy_is_matched_as_the_base_the_switch_loads(world, monkeypatch):
    base = "black-forest-labs/flux-3-image-klein"
    copy = "unsloth/flux-3-image-klein"
    seen = []

    async def as_base(arguments, prompt, swap, ticket, abort, deadline, name, pick, mode, workdir):
        seen.append((name, pick.model_id))
        return "done"

    downloaded = {copy: media_model_index.MediaModelPick(copy, copy, None, "pipeline")}
    monkeypatch.setattr(
        media_auto_switch, "resolve_local_media_model", lambda name, task: downloaded.get(name)
    )
    monkeypatch.setattr(tool, "_swap_and_render_as", as_base)
    _call(world, {"model": copy, "prompt": "a fox"})
    # The copy itself is gone and only its base is downloaded.
    downloaded.clear()
    downloaded[base] = media_model_index.MediaModelPick(base, base, None, "pipeline")
    _call(world, {"model": copy, "prompt": "a fox"})
    assert seen == [(copy, base), (copy, base)]


def test_a_model_another_request_loaded_first_stays_after_a_beside_run(world, llm, monkeypatch):
    complete = tool._complete_llm

    async def loaded_meanwhile(name, prompt, subject):
        # Between this call's check and its own request.
        llm.loaded.add(name)
        return await complete(name, prompt, subject)

    monkeypatch.setattr(tool, "_complete_llm", loaded_meanwhile)
    result = _call(world, {"model": "org/other-llm", "prompt": "hi", "unload_chat_model": "false"})
    assert "echo: hi" in result
    assert llm.calls == [("ask", "org/other-llm")]
    assert llm.loaded == {"org/other-llm"}


def test_an_llm_swap_is_refused_while_a_media_job_runs(world, llm, monkeypatch):
    from core.inference.chat_media_swap import ERR_MEDIA_BUSY

    monkeypatch.setattr(tool, "_any_media_job", lambda: True)
    args = {"model": "org/other-llm", "prompt": "hi"}
    assert _call(world, {**args, "unload_chat_model": "true"}) == ERR_MEDIA_BUSY
    assert llm.calls == [] and world.chat == CHAT
    # Beside the chat model nothing is evicted, so the job does not matter.
    assert "echo: hi" in _call(world, {**args, "unload_chat_model": "false"})


def test_the_model_answering_the_chat_is_not_asked(world, llm, monkeypatch):
    from core.inference import model_slots
    from core.scheduled_tasks import scheduler
    from state.active_generations import ActiveGeneration

    args = {"model": "org/other-llm", "prompt": "hi"}
    refused = tool.ERR_OWN_MODEL.format(model = "org/other-llm")
    own = threading.Event()
    llm.loaded.add("org/other-llm")
    kept = SimpleNamespace(generations = set())
    monkeypatch.setattr(model_slots, "slots", [kept])
    # The model is served by the kept slot only.
    monkeypatch.setattr(
        scheduler, "_primary_serves", lambda name: model_slots.routed_slot.get() is kept
    )
    with ActiveGeneration(own):
        assert "echo: hi" in _call(world, args, cancel_event = own)
        kept.generations.add(own)
        assert _call(world, args, cancel_event = own) == refused
    # A chat on an external provider holds no slot of the local model.
    kept.generations.clear()
    monkeypatch.setattr(scheduler, "_primary_serves", lambda name: True)
    with ActiveGeneration(own):
        assert _call(world, args, cancel_event = own) == refused
    with ActiveGeneration(own, external = True):
        assert "echo: hi" in _call(world, args, cancel_event = own)


@pytest.mark.parametrize("gate", ["switch", "load", "chat", DIFFUSION, VIDEO])
@pytest.mark.parametrize("kind", ["llm", "image"])
def test_nothing_else_starts_between_the_unload_and_the_chat_model_coming_back(
    world, llm, monkeypatch, gate, kind
):
    from core.inference import media_keepwarm

    enter = {
        "load": llama_keepwarm.model_load_gate,
        "chat": llama_keepwarm.inference_lifecycle_gate,
    }
    seen = []

    async def other_request():
        if gate == "switch":
            await inference._acquire_swap_gate()
            seen.append(world.chat)
            inference._auto_switch_process_lock.release()
            return
        entered = enter[gate]() if gate in enter else media_keepwarm.admission_gate(gate)
        async with entered:
            seen.append(world.chat)

    others = []

    def arrive():
        # From another request, so outside this call's context.
        loop = media_chat_tools._server_loop
        others.append(asyncio.run_coroutine_threadsafe(other_request(), loop))

    async def ours(name, prompt, subject):
        threading.Thread(target = arrive).start()
        await asyncio.sleep(0.2)
        async with llama_keepwarm.model_load_gate(), llama_keepwarm.inference_lifecycle_gate():
            return "ok", False

    async def generate(
        request,
        ticket,
        pinned_resident = None,
    ):
        await ours("", "", "")
        await media_keepwarm.begin_request(DIFFUSION)
        media_keepwarm.end_request(DIFFUSION)
        return SimpleNamespace(images = [SimpleNamespace(id = "a" * 10, width = 1, height = 1, seed = 1)])

    monkeypatch.setattr(tool, "_complete_llm", ours)
    monkeypatch.setattr(generate_image_tool, "_generate", generate)
    model = "org/other-llm" if kind == "llm" else "org/image-model"
    result = _call(world, {"model": model, "prompt": "hi", "unload_chat_model": "true"})
    assert "loaded back" in result
    others[0].result(5)
    assert seen == [CHAT]


def test_other_chats_go_on_while_an_image_renders_beside_the_chat_model(world, monkeypatch):
    from core.inference import media_keepwarm

    world.fits_beside = True
    generate = generate_image_tool._generate
    locked = []

    async def records(request, ticket, **kwargs):
        def look():
            locked.append(
                (
                    llama_keepwarm._lifecycle_lock.locked(),
                    llama_keepwarm._load_lock.locked(),
                    media_keepwarm._TRACKERS[DIFFUSION].gate.locked(),
                )
            )

        thread = threading.Thread(target = look)
        thread.start()
        await asyncio.to_thread(thread.join)
        return await generate(request, ticket)

    monkeypatch.setattr(generate_image_tool, "_generate", records)
    result = _call(world, {"model": "org/image-model", "prompt": "a fox"})
    assert "stayed loaded" in result
    assert locked == [(False, False, True)]


def test_a_chat_model_that_lands_while_the_swap_waits_for_the_gates_is_put_back(world, monkeypatch):
    """No chat model yet, so nothing to keep; the load holding the gates then brings one in."""
    monkeypatch.setattr(gpu_arbiter, "would_evict", lambda owner, **kw: world.chat is not None)
    world.chat = None
    out = []
    call = threading.Thread(
        target = lambda: out.append(
            _call(
                world,
                {"model": "org/image-model", "prompt": "a fox", "unload_chat_model": "true"},
            )
        )
    )
    with llama_keepwarm._load_lock:
        call.start()
        time.sleep(0.5)
        assert world.calls == []
        world.chat = CHAT
    call.join(30)
    assert "loaded back" in out[0]
    assert world.calls[-1] == ("restore", CHAT) and world.chat == CHAT


def test_a_cpu_only_torch_does_not_prove_the_chat_model_stays(world, monkeypatch):
    """A Vulkan or CUDA sd.cpp build takes the GPU from the chat model all the same."""
    from core.inference import diffusion_device

    monkeypatch.setattr(
        diffusion_device,
        "resolve_diffusion_device_target",
        lambda *a, **kw: SimpleNamespace(device = "cpu"),
    )
    result = _call(
        world, {"model": "org/image-model", "prompt": "a fox", "unload_chat_model": "true"}
    )
    assert "loaded back" in result
    assert world.calls[-1] == ("restore", CHAT) and world.chat == CHAT


def test_a_busy_model_gate_refuses_the_swap_instead_of_waiting_forever(world, llm, monkeypatch):
    from core.inference.chat_media_swap import ERR_BUSY

    monkeypatch.setattr(tool, "_HOLD_WAIT_S", 0.1)
    with llama_keepwarm._load_lock:
        result = _call(
            world, {"model": "org/other-llm", "prompt": "hi", "unload_chat_model": "true"}
        )
    assert result == ERR_BUSY
    assert llm.calls == [] and world.chat == CHAT
