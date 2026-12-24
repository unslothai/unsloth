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
    ensure_model,
    generate_image_tool,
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
        mlx_chat = None,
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
    monkeypatch.setattr(ensure_model, "media_load_keeps_chat", lambda owner: state.fits_beside)
    monkeypatch.setattr(
        media_chat_tools,
        "media_chat_status",
        lambda task: STATUS if state.backend.resident else None,
    )

    async def load_image(
        owner,
        name,
        pick,
        subject,
        deadline,
        abort,
        before_load = None,
        load_token = None,
    ):
        if before_load is not None:
            await before_load()
        state.calls.append(("load", name, subject))
        state.chat = None if not state.fits_beside else state.chat
        state.backend.resident = True

    async def unload_image(owner, subject, load_token):
        state.calls.append(("unload",))
        state.backend.resident = False

    async def restore_chat(swap, subject):
        state.calls.append(("restore", swap.chat_identity))
        if state.restore_failure:
            return state.restore_failure
        if swap.chat_identity is not None:
            state.chat = swap.chat_identity
        return None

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
    monkeypatch.setattr(tool, "_restore_chat", restore_chat)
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
    assert [c[0] for c in world.calls] == ["generate", "restore"]
    # Nothing was evicted, so the restore has no identity to bring back.
    assert world.calls[-1] == ("restore", None)
    assert world.backend.resident


def test_a_model_that_fits_beside_the_chat_is_unloaded_but_the_chat_is_untouched(world):
    world.fits_beside = True
    _call(world, {"model": "org/image-model", "prompt": "a red fox"})
    assert [c[0] for c in world.calls] == ["load", "generate", "unload", "restore"]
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


def test_a_non_gguf_chat_that_would_be_evicted_is_refused_before_anything_loads(world, monkeypatch):
    import core.inference as core_inference

    world.chat = None
    monkeypatch.setattr(
        core_inference, "get_inference_backend", lambda: SimpleNamespace(active_model_name = "mlx/x")
    )
    result = _call(world, {"model": "org/image-model", "prompt": "a red fox"})
    assert result == tool.ERR_NON_GGUF_CHAT
    assert world.calls == []


def test_a_decision_model_is_refused_while_a_non_gguf_chat_holds_the_gpu(world, monkeypatch):
    import core.inference as core_inference
    from core.systemone import catalog, laya_runtime
    from routes import systemone

    seen = []

    async def decide(checkpoint, state, questions):
        seen.append("decide")
        return {}

    world.chat = None
    monkeypatch.setattr(
        core_inference, "get_inference_backend", lambda: SimpleNamespace(active_model_name = "hf/x")
    )
    monkeypatch.setattr(tool, "_decision_model", lambda name: "laya" if name == "laya" else None)
    monkeypatch.setattr(systemone, "_decide", decide)
    monkeypatch.setattr(systemone, "_require_enabled", lambda: None)
    monkeypatch.setattr(catalog, "resolve", lambda name: object())
    monkeypatch.setattr(laya_runtime, "unload", lambda **kw: seen.append("unload"))
    args = {"model": "laya", "prompt": "an email", "questions": {"urgent": {"type": "noul"}}}
    assert _call(world, {**args, "unload_chat_model": "false"}) == tool.ERR_KEEP_NO_FIT.format(
        model = "laya", kind = "model"
    )
    assert _call(world, {**args, "unload_chat_model": "auto"}) == tool.ERR_NON_GGUF_CHAT
    assert seen == []


def test_restore_chat_is_a_no_op_when_nothing_was_evicted_or_the_chat_is_back(monkeypatch):
    swap = tool._Swap()
    assert asyncio.run(tool._restore_chat(swap, "owner")) is None
    swap.chat_identity = CHAT
    monkeypatch.setattr(llama_keepwarm, "loaded_identity", lambda: CHAT)
    assert asyncio.run(tool._restore_chat(swap, "owner")) is None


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

    async def load_image(
        owner,
        name,
        pick,
        subject,
        deadline,
        abort,
        before_load = None,
        load_token = None,
    ):
        seen.append(multi_model_settings.get_multi_model_mode())
        await load(owner, name, pick, subject, deadline, abort, before_load)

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
    assert [c[0] for c in world.calls] == ["load", "generate", "unload", "restore"]
    assert world.chat == CHAT


def test_keep_that_does_not_fit_is_refused_and_loads_nothing(world):
    result = _call(
        world, {"model": "org/image-model", "prompt": "a fox", "unload_chat_model": "false"}
    )
    assert result.startswith("Error: 'org/image-model' does not fit beside the chat model")
    assert [c[0] for c in world.calls] == ["restore"]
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


def test_put_back_waits_for_the_setup_before_restoring(monkeypatch):
    _preflight_world(monkeypatch)
    calls = []

    async def unload_image(owner, subject, load_token):
        calls.append("unload")

    async def restore_chat(swap, subject):
        calls.append("restore")

    monkeypatch.setattr(tool, "_unload_media", unload_image)
    monkeypatch.setattr(tool, "_restore_chat", restore_chat)

    async def scenario():
        lock = tool._switch_lock(DIFFUSION)
        await lock.acquire()
        swap = tool._Swap()
        swap.loaded_media = True
        put_back = asyncio.ensure_future(tool._put_back(swap, "alice"))
        await asyncio.sleep(0.1)
        assert calls == []
        lock.release()
        await put_back

    asyncio.run(scenario())
    assert calls == ["unload", "restore"]


def test_a_slow_switch_is_waited_out(monkeypatch):
    from core.inference import media_auto_switch
    from core.inference.media_switch_errors import slow_switch

    seen = {}

    async def switch(name, *, owner, current_subject, openai_errors, before_load, load_token):
        raise slow_switch("image", openai_errors)

    async def wait(owner, name, pick, deadline, abort):
        seen["waited"] = True

    monkeypatch.setattr(media_auto_switch, "maybe_auto_switch_media_model", switch)
    monkeypatch.setattr(tool, "_await_loaded", wait)
    asyncio.run(
        tool._load_media(DIFFUSION, "org/image-model", PICK, "alice", 1e18, threading.Event())
    )
    assert seen == {"waited": True}


@pytest.mark.parametrize(
    "unload, expected", [("false", "does not fit beside"), (None, "set to Always")]
)
def test_always_refusal_names_the_argument_only_when_it_set_always(
    world, monkeypatch, unload, expected
):
    from core.inference.media_switch_errors import refuse

    async def refused(
        owner,
        name,
        pick,
        subject,
        deadline,
        abort,
        before_load = None,
        load_token = None,
    ):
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

    async def refused(
        owner,
        name,
        pick,
        subject,
        deadline,
        abort,
        before_load = None,
        load_token = None,
    ):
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

    async def unload_media(owner, subject, load_token):
        state.owners.append(("unload", owner))
        await unload(owner, subject, load_token)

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


def test_put_back_waits_for_another_render_on_the_backend(monkeypatch):
    backend = _preflight_world(monkeypatch)
    state = {"active": True}
    backend.generate_progress = lambda: {"active": state["active"]}
    calls = []

    async def unload_media(owner, subject, load_token):
        calls.append("unload")

    async def restore_chat(swap, subject):
        calls.append("restore")

    monkeypatch.setattr(tool, "_unload_media", unload_media)
    monkeypatch.setattr(tool, "_restore_chat", restore_chat)

    async def scenario():
        swap = tool._Swap()
        swap.loaded_media = True
        put_back = asyncio.ensure_future(tool._put_back(swap, "alice"))
        await asyncio.sleep(0.1)
        assert calls == []
        state["active"] = False
        await put_back

    asyncio.run(scenario())
    assert calls == ["unload", "restore"]


def _note_load(started = True):
    """What the switch's own check does when a request loads its model."""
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
    monkeypatch.setattr(scheduler, "_primary_serves", lambda name: name in state.loaded)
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
    from utils import systemone_settings

    seen = []

    async def decide(checkpoint, state, questions):
        seen.append(state)
        return {"urgent": {"p": 0.9}}

    monkeypatch.setattr(tool, "_decision_model", lambda name: "laya" if name == "laya" else None)
    monkeypatch.setattr(tool, "_evict_chat_model", lambda: setattr(world, "chat", None))
    monkeypatch.setattr(systemone_settings, "get_model", lambda: "laya")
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
    async def no_switch(
        owner,
        name,
        pick,
        subject,
        deadline,
        abort,
        before_load = None,
        load_token = None,
    ):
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


def test_a_different_model_in_the_chat_seat_is_not_reported_as_restored(monkeypatch):
    swap = tool._Swap()
    swap.chat_identity = CHAT
    other = ("/models/other.gguf", "Q4_K_M", "org/other-GGUF")
    monkeypatch.setattr(llama_keepwarm, "loaded_identity", lambda: other)
    assert asyncio.run(tool._restore_chat(swap, "owner")) == "another model was loaded in its place"


@pytest.mark.parametrize("landed", [CHAT, ("/models/other.gguf", "Q4_K_M", "org/other-GGUF")])
def test_a_put_back_reloads_that_model_and_keeps_it_a_user_pick(monkeypatch, landed):
    backend = SimpleNamespace(_loaded_by_user_action = False)
    seat = {"model": None}

    async def switch(model, request, subject):
        seat["model"] = landed

    monkeypatch.setattr(llama_keepwarm, "loaded_identity", lambda: seat["model"])
    monkeypatch.setattr(llama_keepwarm, "stash_for_reload", lambda identity, launch: None)
    monkeypatch.setattr(inference, "_maybe_auto_switch_model", switch)
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: backend)
    monkeypatch.setattr(inference, "_loaded_slot_ident", lambda: None)
    swap = tool._Swap()
    swap.chat_identity, swap.chat_user_loaded = CHAT, True
    failure = asyncio.run(tool._restore_chat(swap, "owner"))
    assert failure == (None if landed == CHAT else "another model was loaded in its place")
    assert backend._loaded_by_user_action is (landed == CHAT)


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
        monkeypatch.setattr(active_generations, "count", lambda *a: 2)
    else:
        monkeypatch.setattr(model_slots, "slots", [object()])
    arguments = {
        "llm": {"model": "org/other-llm"},
        "image": {"model": "org/image-model"},
        "decision": {"model": "laya", "questions": {"urgent": {"type": "noul"}}},
    }[kind]
    result = _call(world, {**arguments, "prompt": "hi", "unload_chat_model": "true"})
    assert result == (ERR_BUSY if why == "other chat" else tool.ERR_KEPT_MODELS)
    assert world.chat == CHAT and llm.calls == []
    assert [c for c in world.calls if c != ("restore", None)] == []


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
    monkeypatch.setattr(active_generations, "count", lambda *a: active["n"])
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


def test_a_chat_using_the_swapped_in_llm_finishes_before_it_is_unloaded(world, llm, monkeypatch):
    from state import active_generations

    active = {"n": 1}
    monkeypatch.setattr(active_generations, "count", lambda *a: active["n"])
    complete = tool._complete_llm

    async def joined(name, prompt, subject):
        active["n"] = 2
        threading.Timer(0.5, lambda: (llm.calls.append("other done"), active.update(n = 1))).start()
        return await complete(name, prompt, subject)

    monkeypatch.setattr(tool, "_complete_llm", joined)
    _call(world, {"model": "org/other-llm", "prompt": "hi", "unload_chat_model": "true"})
    assert llm.calls == [("evict",), ("ask", "org/other-llm"), "other done", ("evict",)]
    assert world.chat == CHAT


def test_an_image_load_checks_again_under_the_switch_gates(world, monkeypatch):
    from core.inference.chat_media_swap import ERR_BUSY
    from state import active_generations

    active = {"n": 1}
    monkeypatch.setattr(active_generations, "count", lambda *a: active["n"])
    load = tool._load_media

    async def chat_started(
        owner,
        name,
        pick,
        subject,
        deadline,
        abort,
        before_load = None,
        load_token = None,
    ):
        active["n"] = 2
        await before_load()
        await load(owner, name, pick, subject, deadline, abort)

    monkeypatch.setattr(tool, "_load_media", chat_started)
    result = _call(
        world, {"model": "org/image-model", "prompt": "a fox", "unload_chat_model": "true"}
    )
    assert result == ERR_BUSY
    assert world.chat == CHAT and "load" not in [c[0] for c in world.calls]


@pytest.mark.parametrize(
    "model, busy, unload, on_gpu, refused",
    [
        ("org/image-model", "video", "true", True, True),
        ("org/image-model", "image", "true", True, True),
        ("org/video-model", "image", "true", True, True),
        ("org/video-model", "video", "false", True, True),
        ("org/image-model", "video", "false", True, False),
        ("org/image-model", "video", "true", False, False),
    ],
)
def test_a_media_load_never_replaces_the_model_a_queued_job_waits_for(
    world, video, monkeypatch, model, busy, unload, on_gpu, refused
):
    from core.inference.chat_media_swap import ERR_MEDIA_BUSY
    from routes import video as video_routes

    queued = {"image": 0, "video": 0}
    monkeypatch.setattr(inference, "queued_image_count", lambda: queued["image"])
    monkeypatch.setattr(video_routes, "queued_video_count", lambda: queued["video"])
    monkeypatch.setattr(media_switch_backends, "load_takes_the_gpu", lambda: on_gpu)
    world.fits_beside = unload == "false"
    load = tool._load_media

    async def queued_meanwhile(*args):
        queued[busy] = 1
        try:
            await load(*args)
        finally:
            queued[busy] = 0

    monkeypatch.setattr(tool, "_load_media", queued_meanwhile)
    result = _call(world, {"model": model, "prompt": "a fox", "unload_chat_model": unload})
    assert (result == ERR_MEDIA_BUSY) is refused
    assert ("load" in [c[0] for c in world.calls]) is not refused
    assert world.chat == CHAT


def test_a_refused_switch_does_not_wait_for_another_render(world, monkeypatch):
    from core.inference.media_switch_errors import busy

    async def refused(*args):
        world.backend.generate_progress = lambda: {"active": True}
        raise busy("image", True)

    async def release(swap, subject):
        raise AssertionError("waited for a render this call has nothing to do with")

    monkeypatch.setattr(tool, "_load_media", refused)
    monkeypatch.setattr(tool, "_release_media", release)
    result = _call(world, {"model": "org/image-model", "prompt": "a fox"})
    assert result.startswith("Error: ") and world.chat == CHAT


def test_a_switch_that_outlives_the_call_starts_no_load(world, monkeypatch):
    from fastapi import HTTPException

    late = {}

    async def gives_up(owner, name, pick, subject, deadline, abort, before_load, load_token):
        late["before_load"] = before_load
        raise HTTPException(status_code = 503, detail = "busy")

    monkeypatch.setattr(tool, "_load_media", gives_up)
    assert _call(world, {"model": "org/image-model", "prompt": "a fox"}) == "Error: busy"
    with pytest.raises(HTTPException) as refused:
        asyncio.run(late["before_load"]())
    assert refused.value.status_code == 409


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
            asyncio.run(tool._unload_media(owner, "alice", "mine"))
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


@pytest.mark.parametrize("owner", [DIFFUSION, VIDEO])
def test_put_back_keeps_the_model_for_jobs_already_queued_on_it(monkeypatch, owner):
    from core.inference import media_keepwarm
    from routes import video as video_routes

    _preflight_world(monkeypatch)
    queued, calls = {"n": 1}, []
    monkeypatch.setattr(video_routes, "queued_video_count", lambda: queued["n"])
    monkeypatch.setattr(inference, "queued_image_count", lambda: queued["n"])

    async def unload_media(owner, subject, load_token):
        # No new job can be admitted between the check and the unload.
        assert media_keepwarm._TRACKERS[owner].gate.locked()
        calls.append("unload")

    monkeypatch.setattr(tool, "_unload_media", unload_media)

    async def scenario():
        swap = tool._Swap()
        swap.owner, swap.loaded_media = owner, True
        put_back = asyncio.ensure_future(tool._put_back(swap, "alice"))
        await asyncio.sleep(0.1)
        assert calls == []
        queued["n"] = 0
        await put_back

    asyncio.run(scenario())
    assert calls == ["unload"]


def test_a_job_that_outlasts_the_put_back_is_not_stopped(world, monkeypatch):
    monkeypatch.setattr(tool, "_RESTORE_WAIT_S", 0.1)
    monkeypatch.setattr(tool, "_LOAD_POLL_S", 0.01)
    world.backend.generate_progress = lambda: {"active": True}
    result = _call(world, {"model": "org/image-model", "prompt": "a fox"})
    assert [c[0] for c in world.calls] == ["load", "generate"]
    assert result.startswith("Generated a")
    assert tool.ERR_RESTORE.format(detail = "another image job is still running") in result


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

    async def restore_chat(swap, subject):
        seen.append(multi_model_settings.get_multi_model_mode())

    monkeypatch.setattr(multi_model_settings, "_read_mode", lambda: "fit")
    multi_model_settings.invalidate_multi_model_cache()
    monkeypatch.setattr(tool, "_restore_chat", restore_chat)
    try:
        _call(world, {"model": "org/image-model", "prompt": "a fox", "unload_chat_model": "true"})
    finally:
        multi_model_settings.invalidate_multi_model_cache()
    assert seen == ["fit"]


@pytest.mark.parametrize("in_primary", [True, False])
def test_leaving_the_chat_seat_keeps_models_loaded_beside_it(monkeypatch, in_primary):
    from core.inference import model_slots
    from core.inference.orchestrator import routed_slot
    from core.scheduled_tasks import scheduler

    calls = []
    extra = SimpleNamespace(generations = {threading.Event()}, account = "bob", last_used = 0.0)
    monkeypatch.setattr(model_slots, "slots", [extra])
    monkeypatch.setattr(
        scheduler, "_primary_serves", lambda name: in_primary or routed_slot.get() is extra
    )
    monkeypatch.setattr(tool, "_evict_chat_model", lambda: calls.append("evict all"))
    monkeypatch.setattr(inference, "_unload_primary", lambda: calls.append("primary"))
    monkeypatch.setattr(inference, "release_chat_gpu_claim", lambda: calls.append("claim"))
    asyncio.run(tool._leave_chat_seat("org/other-llm"))
    assert calls == (["primary", "claim"] if in_primary else [])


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


def test_an_npu_chat_is_not_swapped_out(world, llm, monkeypatch):
    world.chat = None
    monkeypatch.setattr(inference, "_resident_npu_model", lambda: "npu/chat")
    result = _call(world, {"model": "org/other-llm", "prompt": "hi", "unload_chat_model": "true"})
    assert result == tool.ERR_NON_GGUF_CHAT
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


def test_a_stop_before_the_media_switch_evicts_keeps_the_chat_model(world, monkeypatch):
    cancel = threading.Event()

    async def stopped_in_setup(
        owner,
        name,
        pick,
        subject,
        deadline,
        abort,
        before_load = None,
        load_token = None,
    ):
        cancel.set()
        while not abort.is_set():
            await asyncio.sleep(0.01)
        await before_load()
        world.chat = None

    monkeypatch.setattr(tool, "_load_media", stopped_in_setup)
    result = _call(
        world,
        {"model": "org/image-model", "prompt": "a fox", "unload_chat_model": "true"},
        cancel_event = cancel,
    )
    assert result == tool.ERR_STOPPED
    assert world.chat == CHAT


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
        state.gate.wait(10)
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


def test_a_stopped_callers_cleanup_waits_for_the_other_chat_on_the_temporary_llm(
    world, llm, monkeypatch
):
    from state.active_generations import ActiveGeneration

    own, other = threading.Event(), threading.Event()
    caller, joined = ActiveGeneration(own), ActiveGeneration(other)
    complete = tool._complete_llm

    async def stopped_midway(name, prompt, subject):
        result = await complete(name, prompt, subject)
        joined.__enter__()
        # The caller's stream closes on the stop, before this call has cleaned up.
        own.set()
        caller.__exit__()

        def finish():
            llm.calls.append("other done")
            joined.__exit__()

        threading.Timer(0.8, finish).start()
        return result

    monkeypatch.setattr(tool, "_complete_llm", stopped_midway)
    caller.__enter__()
    try:
        _call(
            world,
            {"model": "org/other-llm", "prompt": "hi", "unload_chat_model": "true"},
            cancel_event = own,
        )
    finally:
        caller.__exit__()
        joined.__exit__()
    assert llm.calls == [("evict",), ("ask", "org/other-llm"), "other done", ("evict",)]
    assert world.chat == CHAT


def test_another_chat_is_seen_after_the_caller_unregisters():
    from core.inference.chat_media_swap import ERR_BUSY
    from state.active_generations import ActiveGeneration

    own = threading.Event()

    async def refusal(own_chat):
        tool._OWN_CHAT.set(own_chat)
        return tool._unload_refusal()

    with ActiveGeneration(own):
        own_chat = tool._own_chat(own)
        assert own_chat is own
    with ActiveGeneration(threading.Event()):
        assert asyncio.run(refusal(own_chat)) == ERR_BUSY
    # A caller registered under an event this call cannot see still counts as one.
    assert tool._own_chat(threading.Event()) is None


@pytest.fixture
def reload(monkeypatch):
    """A put back over the real reload, whose switch runs the request's own check first."""
    from core.inference import gpu_residency, model_slots
    from routes import video as video_routes

    state = SimpleNamespace(
        chat = None, busy = set(), policy = "off", loads = 0, refused = 0, primary_only = []
    )

    async def switch(model, request, subject):
        try:
            inference._check_switch_precondition(request)
        except RuntimeError:
            state.refused += 1
            raise
        state.loads += 1
        state.primary_only.append(model_slots.primary_only.get())
        state.chat = CHAT

    monkeypatch.setattr(llama_keepwarm, "loaded_identity", lambda: state.chat)
    monkeypatch.setattr(llama_keepwarm, "stash_for_reload", lambda identity, launch: None)
    monkeypatch.setattr(inference, "_maybe_auto_switch_model", switch)
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: SimpleNamespace())
    monkeypatch.setattr(inference, "_loaded_slot_ident", lambda: None)
    monkeypatch.setattr(gpu_residency, "_media_busy", lambda owner: (False, owner in state.busy))
    monkeypatch.setattr(gpu_residency, "current_policy", lambda: state.policy)
    monkeypatch.setattr(inference, "queued_image_count", lambda: int("queued image" in state.busy))
    monkeypatch.setattr(
        video_routes, "queued_video_count", lambda: int("queued video" in state.busy)
    )
    monkeypatch.setattr(tool, "_LOAD_POLL_S", 0.01)
    state.swap = tool._Swap()
    state.swap.chat_identity = CHAT
    return state


@pytest.mark.parametrize("job", [DIFFUSION, VIDEO, "queued image", "queued video"])
def test_the_chat_reload_waits_for_any_image_or_video_job(reload, job):
    reload.busy.add(job)

    async def scenario():
        restore = asyncio.ensure_future(tool._restore_chat(reload.swap, "owner"))
        await asyncio.sleep(0.2)
        assert reload.loads == 0 and reload.refused and not restore.done()
        reload.busy.clear()
        return await restore

    assert asyncio.run(scenario()) is None
    assert reload.chat == CHAT


def test_a_media_job_that_outlasts_the_reload_wait_is_reported(reload, monkeypatch):
    monkeypatch.setattr(tool, "_RESTORE_WAIT_S", 0.05)
    reload.busy.add(VIDEO)
    failure = asyncio.run(tool._restore_chat(reload.swap, "owner"))
    assert failure == "another image or video job is still running"
    assert reload.loads == 0


def test_the_chat_reload_loads_into_the_primary(reload):
    from core.inference import model_slots

    async def restore():
        assert await tool._restore_chat(reload.swap, "alice") is None
        return model_slots.primary_only.get()

    assert asyncio.run(restore()) is False
    assert reload.primary_only == [True]


def test_the_chat_reload_does_not_wait_when_it_evicts_nothing(reload):
    reload.policy = "always"
    reload.busy.add(VIDEO)
    assert asyncio.run(tool._restore_chat(reload.swap, "owner")) is None
    assert reload.loads == 1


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


@pytest.mark.parametrize("mode", ["off", "always"])
@pytest.mark.parametrize("why", [None, "media job", "seat taken"])
def test_a_switch_request_is_checked_right_before_it_loads(monkeypatch, mode, why):
    from core.inference.chat_media_swap import ERR_MEDIA_BUSY
    from utils.multi_model_settings import multi_model_mode_for_request

    monkeypatch.setattr(tool, "_any_media_job", lambda: why == "media job")
    monkeypatch.setattr(tool, "_seat_taken", lambda: why == "seat taken")

    async def scenario():
        loads = []
        tool._LOADS.set(loads)
        with multi_model_mode_for_request(mode):
            request = tool._switch_request("library-model-ask")
            try:
                inference._check_switch_precondition(request)
            except HTTPException as exc:
                return loads, "Error: " + exc.detail
        return loads, None

    loads, refusal = asyncio.run(scenario())
    if mode == "off" and why:
        assert loads == []
        assert refusal == (ERR_MEDIA_BUSY if why == "media job" else tool.ERR_SEAT_TAKEN)
    else:
        assert loads == ["library-model-ask"] and refusal is None


@pytest.mark.parametrize("engine", ["gguf", "transformers"])
def test_a_model_loaded_while_the_reload_waits_is_not_replaced(reload, monkeypatch, engine):
    other = ("/models/other.gguf", "Q4_K_M", "org/other-GGUF")
    taken = {"by": None}
    check = inference._check_switch_precondition

    def load_finishes_first(request):
        # The other load held the gate this reload waited on.
        taken["by"] = "org/other"
        reload.chat = other if engine == "gguf" else None
        check(request)

    monkeypatch.setattr(inference, "_loaded_slot_ident", lambda: taken["by"])
    monkeypatch.setattr(inference, "_check_switch_precondition", load_finishes_first)
    failure = asyncio.run(tool._restore_chat(reload.swap, "owner"))
    assert failure == "another model was loaded in its place"
    assert reload.loads == 0 and reload.refused == 1
