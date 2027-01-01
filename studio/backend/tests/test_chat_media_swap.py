# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The chat image swap: order of operations, chat always restored, cancel, tool wiring."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time

import pytest

from core.inference import chat_media_swap as swap
from core.inference import generate_image_tool as tool
from core.inference import media_chat_tools
from utils.account_context import OWNER

ORDER = [
    "chat_kv_saved",
    "chat_unloaded",
    "image_loaded",
    "image_generated",
    "image_unloaded",
    "chat_reloaded",
    "tool_result_returned",
]
KV = {"slots": [{"id": 0, "filename": "resume-x-slot0.bin", "n_saved": 42}]}
LAUNCH = {"kwargs": {"n_ctx": 4096, "n_gpu_layers": -1}, "cpu_fallback": False}


class Log(list):
    def add(self, *item):
        self.append(item)


class FakeChat:
    def __init__(
        self,
        log,
        *,
        fail = None,
        reload_failures = 0,
        kv = KV,
    ):
        self.log = log
        self.fail = fail or set()
        self.reload_failures = reload_failures
        self.kv = kv
        self.resident = True
        self.loaded_with = None
        self.discarded = []

    async def snapshot(self):
        if "snapshot_none" in self.fail:
            return None
        return swap.ChatSnapshot(
            identity = ("org/Qwen-GGUF", "Q4_K_M", "org/Qwen-GGUF"),
            launch = LAUNCH,
            model = "org/Qwen-GGUF",
            context_length = 4096,
        )

    async def save_kv(self, snap, should_abort):
        self.log.add("chat.save_kv", snap.identity)
        if "save_kv" in self.fail:
            raise RuntimeError("slot save failed")
        return self.kv

    async def unload(self, snap):
        self.log.add("chat.unload")
        if "unload_before" in self.fail:
            raise RuntimeError("another account is generating")
        self.resident = False
        if "unload_after" in self.fail:
            raise RuntimeError("evictor raised after the kill")

    async def is_resident(self, snap):
        return self.resident

    async def reload(self, snap, kv):
        self.log.add("chat.reload", snap.identity, snap.launch, kv)
        if self.reload_failures:
            self.reload_failures -= 1
            raise RuntimeError("llama-server did not start")
        self.resident = True
        self.loaded_with = (snap.identity, snap.launch, kv)

    async def discard_kv(self, kv):
        self.log.add("chat.discard_kv", kv)
        self.discarded.append(kv)


class FakeImage:
    def __init__(
        self,
        log,
        *,
        fail = None,
        chat = None,
        block = None,
    ):
        self.log = log
        self.fail = fail or set()
        self.chat = chat
        self.block = block
        self.loaded = False

    async def load(self, name, should_abort):
        assert self.chat is None or not self.chat.resident
        self.log.add("image.load", name)
        if self.block == "load":
            while not should_abort():
                await asyncio.sleep(0.01)
            raise swap.SwapStopped()
        if "load" in self.fail:
            raise RuntimeError("out of memory loading the image model")
        self.loaded = True

    async def generate(self, should_abort):
        self.log.add("image.generate")
        if self.block == "generate":
            while not should_abort():
                await asyncio.sleep(0.01)
            return swap.ERR_STOPPED
        if "generate" in self.fail:
            raise RuntimeError("render failed")
        return "Generated a 512x512 image (seed 1) and saved it as generated-image-1.png."

    async def unload(self):
        self.log.add("image.unload")
        if "unload" in self.fail:
            raise RuntimeError("unload failed")
        self.loaded = False


def _trip(chat, media, **kw):
    return swap.RoundTrip(chat = chat, media = media, image_model = "unsloth/sdxl-turbo", **kw)


def test_order_of_operations_and_same_settings():
    log = Log()
    chat = FakeChat(log)
    media = FakeImage(log, chat = chat)
    trip = _trip(chat, media)
    result = asyncio.run(trip.run())
    assert result.startswith("Generated a 512x512 image")
    assert trip.events == ORDER
    assert [entry[0] for entry in log] == [
        "chat.save_kv",
        "chat.unload",
        "image.load",
        "image.generate",
        "image.unload",
        "chat.reload",
    ]
    assert chat.loaded_with == (("org/Qwen-GGUF", "Q4_K_M", "org/Qwen-GGUF"), LAUNCH, KV)
    assert chat.resident and not media.loaded
    assert set(trip.timings) >= {
        "chat_kv_saved",
        "chat_unloaded",
        "image_loaded",
        "image_generated",
        "image_unloaded",
        "chat_reloaded",
        "total",
    }


@pytest.mark.parametrize("step", ["load", "generate"])
def test_media_failure_restores_chat(step):
    log = Log()
    chat = FakeChat(log)
    media = FakeImage(log, fail = {step}, chat = chat)
    trip = _trip(chat, media)
    result = asyncio.run(trip.run())
    assert result.startswith("Error: image generation failed:")
    assert chat.resident and chat.loaded_with[2] == KV
    assert log[-2][0] == "image.unload" and log[-1][0] == "chat.reload"


def test_image_unload_failure_still_restores_chat_and_returns_image():
    log = Log()
    chat = FakeChat(log)
    trip = _trip(chat, FakeImage(log, fail = {"unload"}, chat = chat))
    result = asyncio.run(trip.run())
    assert result.startswith("Generated")
    assert chat.resident


def test_kv_save_failure_still_swaps_without_kv():
    log = Log()
    chat = FakeChat(log, fail = {"save_kv"})
    trip = _trip(chat, FakeImage(log, chat = chat))
    assert asyncio.run(trip.run()).startswith("Generated")
    assert chat.loaded_with[2] is None


def test_refused_eviction_leaves_chat_alone():
    log = Log()
    chat = FakeChat(log, fail = {"unload_before"})
    media = FakeImage(log, chat = chat)
    trip = _trip(chat, media)
    result = asyncio.run(trip.run())
    assert result == "Error: image generation failed: another account is generating"
    assert [e[0] for e in log] == ["chat.save_kv", "chat.unload", "chat.discard_kv"]
    assert chat.discarded == [KV] and chat.resident


def test_eviction_that_raised_after_unloading_still_reloads():
    log = Log()
    chat = FakeChat(log, fail = {"unload_after"})
    trip = _trip(chat, FakeImage(log, chat = chat))
    result = asyncio.run(trip.run())
    assert result.startswith("Error: image generation failed")
    assert chat.resident and log[-1][0] == "chat.reload"
    assert not any(e[0].startswith("image.") for e in log)


def test_reload_retries_once_without_kv():
    log = Log()
    chat = FakeChat(log, reload_failures = 1)
    trip = _trip(chat, FakeImage(log, chat = chat))
    assert asyncio.run(trip.run()).startswith("Generated")
    reloads = [e for e in log if e[0] == "chat.reload"]
    assert [r[3] for r in reloads] == [KV, None]
    assert chat.resident


def test_reload_failing_twice_is_reported():
    log = Log()
    chat = FakeChat(log, reload_failures = 2)
    trip = _trip(chat, FakeImage(log, chat = chat))
    with pytest.raises(swap.ChatNotRestored):
        asyncio.run(trip.run())


def test_no_swappable_chat_changes_nothing():
    log = Log()
    chat = FakeChat(log, fail = {"snapshot_none"})
    with pytest.raises(swap.SwapUnavailable):
        asyncio.run(_trip(chat, FakeImage(log, chat = chat)).run())
    assert log == []


def test_a_chat_admitted_before_the_gate_stops_the_swap():
    """The gate blocks new admissions but does not drain one already running: re-read under the gate."""
    log = Log()
    chat = FakeChat(log)
    media = FakeImage(log, chat = chat)
    held = []

    @contextlib.asynccontextmanager
    async def gate():
        held.append(True)
        yield

    trip = _trip(chat, media, hold_requests = gate, still_alone = lambda: not held)
    with pytest.raises(swap.SwapUnavailable, match = "another chat is generating"):
        asyncio.run(trip.run())
    assert held == [True]
    assert [entry[0] for entry in log] == [], "chat is never saved, unloaded or replaced"
    assert chat.resident


def test_a_running_media_job_stops_the_swap_before_chat_is_touched():
    """A video rendering beside chat is never evicted (and cancelled) to make room for the image."""
    log = Log()
    chat = FakeChat(log)
    media = FakeImage(log, chat = chat)
    trip = _trip(chat, media, media_busy = lambda: True)
    with pytest.raises(swap.SwapUnavailable, match = "image or video job is running"):
        asyncio.run(trip.run())
    assert [entry[0] for entry in log] == []
    assert chat.resident


@pytest.mark.parametrize("where", ["load", "generate"])
def test_cancel_mid_swap_restores_chat(where):
    log = Log()
    chat = FakeChat(log)
    media = FakeImage(log, chat = chat, block = where)
    stopped = []
    trip = _trip(chat, media, on_cancel = lambda: stopped.append(True))

    async def go():
        task = asyncio.ensure_future(trip.run())
        while not any(e[0] == f"image.{where}" for e in log):
            await asyncio.sleep(0.01)
        trip.stop()
        return await task

    assert asyncio.run(go()) == swap.ERR_STOPPED
    assert stopped == [True]
    assert chat.resident and chat.loaded_with[2] == KV
    assert log[-2][0] == "image.unload" and log[-1][0] == "chat.reload"


def test_cancel_before_start_discards_kv():
    log = Log()
    chat = FakeChat(log)
    trip = _trip(chat, FakeImage(log, chat = chat))
    trip.cancel.set()
    assert asyncio.run(trip.run()) == swap.ERR_STOPPED
    assert [e[0] for e in log] == []


@pytest.fixture
def server_loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target = loop.run_forever, daemon = True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)
    loop.close()


def _patch_adapters(
    monkeypatch,
    log,
    chat_box,
    block = None,
):
    def make_chat(subject):
        chat_box["chat"] = FakeChat(log)
        return chat_box["chat"]

    def make_image(subject, render):
        return FakeImage(log, chat = chat_box["chat"], block = block)

    import core.inference.gpu_residency as residency
    import core.inference.media_switch_backends as backends

    monkeypatch.setattr(swap, "StudioChat", make_chat)
    monkeypatch.setattr(swap, "StudioImage", make_image)
    # Off on a GPU image device: the up-front swap, whatever this host or its settings say.
    monkeypatch.setattr(residency, "current_policy", lambda: "off")
    monkeypatch.setattr(backends, "load_takes_the_gpu", lambda: True)
    monkeypatch.setenv(swap.SWAP_MODEL_ENV, "unsloth/sdxl-turbo")
    from state import active_generations

    monkeypatch.setattr(active_generations, "count", lambda *a, **k: 1)


def test_run_in_tool_from_the_tool_thread(monkeypatch, server_loop):
    import time

    log, box = Log(), {}
    _patch_adapters(monkeypatch, log, box)
    result = swap.run_in_tool(
        loop = server_loop,
        account = OWNER,
        render = None,
        cancel_event = threading.Event(),
        render_limit_s = 30,
        stop_render = lambda: None,
    )
    assert result.startswith("Generated")
    assert box["chat"].resident


def test_run_in_tool_turn_cancel(monkeypatch, server_loop):
    import time

    log, box = Log(), {}
    _patch_adapters(monkeypatch, log, box, block = "generate")
    cancel = threading.Event()
    stopped = threading.Event()
    threading.Timer(0.3, cancel.set).start()
    result = swap.run_in_tool(
        loop = server_loop,
        account = OWNER,
        render = None,
        cancel_event = cancel,
        render_limit_s = 30,
        stop_render = stopped.set,
    )
    assert result == swap.ERR_STOPPED
    assert stopped.is_set()
    assert box["chat"].resident and log[-1][0] == "chat.reload"


def test_run_in_tool_timeout(monkeypatch, server_loop):
    import time

    log, box = Log(), {}
    _patch_adapters(monkeypatch, log, box, block = "load")
    result = swap.run_in_tool(
        loop = server_loop,
        account = OWNER,
        render = None,
        cancel_event = None,
        render_limit_s = 0.2,
        stop_render = lambda: None,
        swap_budget_s = 0.2,
    )
    assert result == "Error: image generation took too long and was stopped."
    assert box["chat"].resident


def test_render_limit_counts_from_the_render(monkeypatch, server_loop):
    """A slow image load does not eat the render's timeout: only the render is held to it."""
    log, box = Log(), {}
    _patch_adapters(monkeypatch, log, box, block = "generate")
    real_load = FakeImage.load

    async def slow_load(self, name, should_abort):
        await asyncio.sleep(0.6)
        return await real_load(self, name, should_abort)

    monkeypatch.setattr(FakeImage, "load", slow_load)
    t0 = time.monotonic()
    result = swap.run_in_tool(
        loop = server_loop,
        account = OWNER,
        render = None,
        cancel_event = None,
        render_limit_s = 0.4,
        stop_render = lambda: None,
        swap_budget_s = 30,
    )
    assert result == "Error: image generation took too long and was stopped."
    # Load 0.6 s, then 0.4 s of render: stopped after both, not at 0.4 s.
    assert time.monotonic() - t0 >= 0.95
    assert [e[0] for e in log].index("image.generate") > 0 and box["chat"].resident


def test_run_in_tool_refuses_beside_another_chat(monkeypatch, server_loop):
    import time

    log, box = Log(), {}
    _patch_adapters(monkeypatch, log, box)
    from state import active_generations

    monkeypatch.setattr(active_generations, "count", lambda *a, **k: 2)
    result = swap.run_in_tool(
        loop = server_loop,
        account = OWNER,
        render = None,
        cancel_event = None,
        render_limit_s = 5,
        stop_render = lambda: None,
    )
    assert result.startswith("Error: another chat is generating")
    assert log == []


def test_run_in_tool_without_default_model(monkeypatch, server_loop):
    import time

    monkeypatch.delenv(swap.SWAP_MODEL_ENV, raising = False)
    monkeypatch.setattr(swap, "default_image_model", lambda: None)
    result = swap.run_in_tool(
        loop = server_loop,
        account = OWNER,
        render = None,
        cancel_event = None,
        render_limit_s = 5,
        stop_render = lambda: None,
    )
    assert result == swap.ERR_NO_DEFAULT


def test_tool_uses_swap_only_when_enabled(monkeypatch, tmp_path):
    monkeypatch.setattr(media_chat_tools, "server_loop", lambda: asyncio.new_event_loop())
    monkeypatch.setattr(media_chat_tools, "media_chat_status", lambda task: None)
    calls = []
    monkeypatch.setattr(swap, "run_in_tool", lambda **kw: calls.append(kw) or "swapped")
    monkeypatch.setenv(swap.SWAP_ENV, "0")
    assert (
        tool.run_generate_image({"prompt": "a cat"}, workdir = str(tmp_path)) == tool.ERR_NOT_LOADED
    )
    assert calls == []
    monkeypatch.setenv(swap.SWAP_ENV, "1")
    assert tool.run_generate_image({"prompt": "a cat"}, workdir = str(tmp_path)) == "swapped"
    assert len(calls) == 1 and callable(calls[0]["render"]) and callable(calls[0]["stop_render"])


def test_explicit_generator_overrides_saved_preference_but_respects_server_disable(monkeypatch):
    from utils import openai_auto_switch_settings

    monkeypatch.delenv(swap.SWAP_ENV, raising = False)
    monkeypatch.setattr(openai_auto_switch_settings, "_cached_setting", lambda *_: False)
    assert not swap.swap_enabled()

    token = swap.request_image_model.set("local/sdxl")
    try:
        assert swap.swap_enabled()
        monkeypatch.setenv(swap.SWAP_ENV, "0")
        assert not swap.swap_enabled()
    finally:
        swap.request_image_model.reset(token)


def test_tool_is_unavailable_while_another_chat_model_is_kept_loaded(monkeypatch):
    from types import SimpleNamespace
    from core.inference import model_slots
    from routes import inference

    monkeypatch.setenv(swap.SWAP_ENV, "1")
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: SimpleNamespace(is_loaded = True))
    monkeypatch.setattr(media_chat_tools, "media_chat_status", lambda task: None)
    monkeypatch.setattr(model_slots, "slots", [])
    assert swap.chat_can_swap()
    assert media_chat_tools.offered_media_chat_tools({"generate_image"})

    model_slots.slots.append(model_slots.ExtraSlot(None, None, "unsloth"))
    assert not swap.chat_can_swap()
    assert media_chat_tools.offered_media_chat_tools({"generate_image"}) == []


def test_explicit_image_status_respects_extra_chat_slots_and_admin_override(monkeypatch):
    from types import SimpleNamespace
    from core.inference import diffusion_engine_router, model_slots
    from routes import inference
    from utils import openai_auto_switch_settings

    monkeypatch.delenv(swap.SWAP_ENV, raising = False)
    monkeypatch.setattr(openai_auto_switch_settings, "_cached_setting", lambda *_: False)
    monkeypatch.setattr(inference, "_loads_anything", lambda: True)
    monkeypatch.setattr(inference.account_access, "resident_hidden", lambda *a: False)
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: SimpleNamespace(is_loaded = True))
    engine = SimpleNamespace(status = lambda: {"loaded": False})
    monkeypatch.setattr(diffusion_engine_router, "get_active_diffusion_engine", lambda: engine)
    monkeypatch.setattr(model_slots, "slots", [])

    def available(**kwargs):
        return asyncio.run(inference.diffusion_status("u", False, **kwargs)).chat_swap_available

    assert not available()
    assert available(explicit_image = True)
    model_slots.slots.append(model_slots.ExtraSlot(None, None, "unsloth"))
    assert not available(explicit_image = True)
    with pytest.raises(swap.SwapUnavailable, match = "other chat models"):
        asyncio.run(swap.StudioChat("u").snapshot())
    model_slots.slots.clear()
    monkeypatch.setenv(swap.SWAP_ENV, "0")
    assert not available(explicit_image = True)


def test_tool_offered_when_swap_can_load_default(monkeypatch):
    monkeypatch.setattr(media_chat_tools, "media_chat_status", lambda task: None)
    monkeypatch.setattr(swap, "chat_can_swap", lambda: False)
    assert media_chat_tools.offered_media_chat_tools({"generate_image"}) == []
    monkeypatch.setattr(swap, "chat_can_swap", lambda: True)
    offered = media_chat_tools.offered_media_chat_tools({"generate_image", "generate_video"})
    assert [t["function"]["name"] for t in offered] == ["generate_image"]


@pytest.mark.parametrize(
    "model, edits",
    [
        ("unsloth/flux-3-image-klein-GGUF:flux-3-image-klein-Q6_K.gguf", True),
        ("unsloth/FLUX.2-klein-4B-GGUF", True),
        ("unsloth/Z-Image-Turbo-GGUF", False),
        (None, True),
    ],
)
def test_the_swap_offers_what_the_model_it_would_load_can_do(monkeypatch, model, edits):
    """An attached picture was ignored and a new one drawn from the text."""
    monkeypatch.setattr(media_chat_tools, "media_chat_status", lambda task: None)
    monkeypatch.setattr(swap, "chat_can_swap", lambda: True)
    monkeypatch.setattr(swap, "named_image_model", lambda: model)
    chosen = swap.attached_pictures.set(("data:image/png;base64,AAAA",))
    try:
        offered = media_chat_tools.offered_media_chat_tools({"generate_image"})
    finally:
        swap.attached_pictures.reset(chosen)
    names = [tool["function"]["name"] for tool in offered]
    assert names == ["generate_image", "edit_picture", "answer_question"]
    assert (tool.edit_workflow(media_chat_tools._workflows_after_swap()) is not None) is edits
    assert "edit_image" not in str(offered)


@pytest.mark.parametrize(
    "file, build, native, edits",
    [
        ("flux-2-klein-4b-Q4_K_M.gguf", None, True, False),
        ("flux-2-klein-4b-Q4_K_M.gguf", None, False, True),
        ("flux-2-klein-4b-Q4_K_M.gguf", "diffusers", True, True),
        ("flux-2-klein-4b-Q4_K_M.gguf", "sd_cpp", False, False),
        ("flux-3-image-klein-Q4_K_M.gguf", None, True, True),
        ("z-image-turbo-Q4_K_M.gguf", None, True, False),
    ],
)
def test_a_swap_is_not_made_for_an_edit_its_engine_cannot_do(
    monkeypatch, file, build, native, edits
):
    """The chat model was unloaded and the image model loaded, only to say that it cannot edit."""
    from core.inference import diffusion_engine_router, media_locality
    from core.inference.media_model_index import MediaModelPick

    pick = MediaModelPick(file, file, file, "gguf")
    monkeypatch.setattr(swap, "named_image_model", lambda: file)
    monkeypatch.setattr(swap, "resolve_swap_pick", lambda name: pick)
    monkeypatch.setattr(diffusion_engine_router, "native_binary_installed", lambda **_: True)
    predicted = "sd_cpp" if native else "diffusers"
    monkeypatch.setattr(
        media_locality, "predicted_engine", lambda *a, engine = None, **k: engine or predicted
    )
    chosen = swap.request_image_build.set(build)
    try:
        assert media_chat_tools.edits_after_swap() is edits
        # The only downloaded model is swapped in without being named.
        monkeypatch.setattr(swap, "named_image_model", lambda: None)
        monkeypatch.setattr(swap, "default_image_model", lambda: file)
        assert media_chat_tools.edits_after_swap() is edits
    finally:
        swap.request_image_build.reset(chosen)


def test_an_engine_chosen_by_hand_does_not_speak_for_a_file_it_cannot_open(monkeypatch):
    from core.inference import diffusion_engine_router
    from core.inference.media_model_index import MediaModelPick

    repo = "black-forest-labs/FLUX.2-klein-4B"
    picks = {
        "pipeline": MediaModelPick(repo, repo, None, "pipeline"),
        "file": MediaModelPick(repo, repo, "flux-2-klein-4b.safetensors", "single_file"),
    }
    monkeypatch.setenv("UNSLOTH_DIFFUSION_CPU_GGUF_DIFFUSERS_FALLBACK", "1")
    monkeypatch.setattr(swap, "resolve_swap_pick", picks.get)
    monkeypatch.setattr(diffusion_engine_router, "native_binary_installed", lambda **_: True)
    chosen = swap.request_image_build.set("sd_cpp")
    try:
        for name in picks:
            monkeypatch.setattr(swap, "named_image_model", lambda: name)
            assert media_chat_tools.edits_after_swap() is True
    finally:
        swap.request_image_build.reset(chosen)


@pytest.mark.parametrize(
    "workflows", [["edit"], ["txt2img"], ["txt2img", "edit"], ["txt2img", "reference"]]
)
def test_a_chat_with_a_picture_gets_a_tool_of_its_own_for_changing_it(monkeypatch, workflows):
    monkeypatch.setattr(
        media_chat_tools, "media_chat_status", lambda task: {"workflows": workflows}
    )
    offered = lambda: {  # noqa: E731
        t["function"]["name"]: t
        for t in media_chat_tools.offered_media_chat_tools({"generate_image"})
    }
    assert "edit_picture" not in offered()
    made = swap.last_made_picture.set("image-12345678.png")
    try:
        tools = offered()
    finally:
        swap.last_made_picture.reset(made)
    assert ("generate_image" in tools) is ("txt2img" in workflows)
    assert "edit_picture" in tools


def _photo(
    width,
    height,
    orientation = None,
):
    import base64
    import io

    from PIL import Image

    image, out, exif = Image.new("RGB", (width, height)), io.BytesIO(), Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    image.save(out, "JPEG", exif = exif)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()


@pytest.mark.parametrize(
    "photo, size",
    [
        ((1200, 1600), (880, 1184)),
        ((1600, 1200, 6), (880, 1184)),
        ((640, 480), (640, 480)),
        ((300, 200), (624, 416)),
    ],
)
def test_a_reference_model_edits_the_photo_in_its_own_shape(photo, size):
    status = {"workflows": ["txt2img", "reference", "inpaint"]}
    chosen = swap.attached_pictures.set((_photo(*photo),))
    try:
        request = tool._build_request({"edit_image": "attached-1"}, "a green hat", status)
        both = tool._build_request(
            {"edit_image": "attached-1"}, "a green hat", {"workflows": ["reference", "edit"]}
        )
    finally:
        swap.attached_pictures.reset(chosen)
    assert request.workflow == "reference" and request.init_image
    assert (request.width, request.height) == size
    # "edit" takes the shape over by itself, but only when no size is sent.
    assert both.workflow == "edit" and not {"width", "height"} & both.model_fields_set


@pytest.mark.parametrize("loaded", [True, False])
def test_a_model_that_cannot_edit_refuses_without_drawing_or_loading(monkeypatch, loaded):
    status = {"workflows": ["txt2img"]}
    monkeypatch.setattr(media_chat_tools, "media_chat_status", lambda t: status if loaded else None)
    monkeypatch.setattr(media_chat_tools, "server_loop", lambda: object())
    monkeypatch.setattr(swap, "chat_can_swap", lambda: True)
    monkeypatch.setattr(swap, "swap_enabled", lambda: True)
    monkeypatch.setattr(swap, "named_image_model", lambda: "unsloth/Z-Image-Turbo-GGUF")
    for name in ("_generate", "_run_with_swap"):
        monkeypatch.setattr(
            tool, name, lambda *a, **k: pytest.fail("nothing may be drawn or loaded")
        )
    chosen = swap.attached_pictures.set((_photo(64, 64),))
    try:
        offered = media_chat_tools.offered_media_chat_tools({"generate_image"})
        said = tool.run_edit_picture({"picture": "newest", "prompt": "night"}, workdir = "")
    finally:
        swap.attached_pictures.reset(chosen)
    assert [t["function"]["name"] for t in offered] == [
        "generate_image",
        "edit_picture",
        "answer_question",
    ]
    # An "Error: ..." text would make the loop tell the model to try another way.
    assert said == tool.CANNOT_EDIT and not said.startswith("Error")


def test_newest_is_the_picture_this_very_reply_made(monkeypatch):
    asked = []
    said = "Generated a 64x64 image (seed 7) and saved it as image-1a2b3c4d.png. Prompt used: a fox"
    monkeypatch.setattr(tool, "_run", lambda arguments, *_: asked.append(arguments) or said)
    tokens = [swap.made_in_this_reply.set([]), swap.attached_pictures.set((_photo(64, 64),))]
    try:
        for given in ({"picture": "newest"}, {"picture": "newest"}, {"picture": "attached-1"}, {}):
            told = tool.run_edit_picture({**given, "prompt": "night"}, workdir = "")
            assert told.startswith(
                "Changed the picture into a 64x64 image (seed 7) and saved it as"
            )
    finally:
        swap.attached_pictures.reset(tokens[1])
        swap.made_in_this_reply.reset(tokens[0])
    assert [a["edit_image"] for a in asked] == [
        "attached-1",
        "image-1a2b3c4d.png",
        "attached-1",
        "image-1a2b3c4d.png",
    ]


def test_default_image_model_order(monkeypatch):
    monkeypatch.delenv(swap.SWAP_MODEL_ENV, raising = False)
    monkeypatch.setattr(swap, "_last_image_model", {})
    import utils.openai_auto_switch_settings as settings

    monkeypatch.setattr(settings, "_cached_setting", lambda key, default, *a: None)
    import core.inference.media_model_index as index

    from core.inference import media_locality
    from core.inference.media_model_index import MediaModelPick

    monkeypatch.setattr(
        index, "available_media_model_ids", lambda task: ["only/one", "only/editor"]
    )
    monkeypatch.setattr(
        index, "resolve_local_media_model", lambda model, **kwargs: MediaModelPick(model, model)
    )
    monkeypatch.setattr(media_locality, "is_edit_only", lambda pick: pick.model_id == "only/editor")
    assert swap.default_image_model() == "only/one"
    swap.remember_image_model("last/used")
    assert swap.default_image_model() == "last/used"
    monkeypatch.setattr(settings, "_cached_setting", lambda key, default, *a: "set/in-settings")
    assert swap.default_image_model() == "set/in-settings"
    monkeypatch.setenv(swap.SWAP_MODEL_ENV, "env/model")
    assert swap.default_image_model() == "env/model"


def test_request_gate_held_until_image_is_gone():
    """New chat requests wait while chat is away; the gate is freed before the reload."""
    import contextlib

    log = Log()
    held = {"now": False}

    @contextlib.asynccontextmanager
    async def gate():
        held["now"] = True
        log.add("gate.enter")
        try:
            yield
        finally:
            held["now"] = False
            log.add("gate.exit")

    chat = FakeChat(log)
    media = FakeImage(log, chat = chat)
    seen = {}
    for name in ("load", "generate", "unload"):
        real = getattr(media, name)

        def wrap(
            *a,
            _real = real,
            _name = name,
        ):
            seen[_name] = held["now"]
            return _real(*a)

        setattr(media, name, wrap)
    real_reload = chat.reload

    async def reload(snap, kv):
        seen["reload"] = held["now"]
        await real_reload(snap, kv)

    chat.reload = reload
    trip = _trip(chat, media, hold_requests = gate)
    assert asyncio.run(trip.run()).startswith("Generated")
    assert seen == {"load": True, "generate": True, "unload": True, "reload": False}
    kinds = [e[0] for e in log]
    assert kinds.index("gate.enter") < kinds.index("chat.save_kv")
    assert kinds.index("image.unload") < kinds.index("gate.exit") < kinds.index("chat.reload")
    assert kinds.count("gate.exit") == 1


class ArbiterImage(FakeImage):
    """fit / always: chat kept when both fit, else evicted (fit) or the load refused (always)."""

    def __init__(
        self,
        log,
        chat,
        *,
        fits,
        policy = "fit",
        **kw,
    ):
        super().__init__(log, **kw)
        self.arb_chat = chat
        self.fits = fits
        self.policy = policy

    async def load(self, name, should_abort):
        self.log.add("image.load", name)
        if not self.fits:
            if self.policy == "always":
                raise RuntimeError("Keep multiple models loaded is set to Always")
            self.arb_chat.resident = False
        self.loaded = True


def test_fit_policy_keeps_both_when_they_fit():
    log = Log()
    chat = FakeChat(log)
    media = ArbiterImage(log, chat, fits = True)
    trip = _trip(chat, media, beside_first = True)
    assert asyncio.run(trip.run()).startswith("Generated")
    kinds = [e[0] for e in log]
    assert "chat.unload" not in kinds and "chat.reload" not in kinds and "image.unload" not in kinds
    assert chat.discarded == [KV] and chat.resident and media.loaded
    assert "image_kept_beside_chat" in trip.events


def test_fit_policy_swaps_when_the_arbiter_evicts_chat():
    log = Log()
    chat = FakeChat(log)
    media = ArbiterImage(log, chat, fits = False)
    trip = _trip(chat, media, beside_first = True)
    assert asyncio.run(trip.run()).startswith("Generated")
    kinds = [e[0] for e in log]
    assert kinds == ["chat.save_kv", "image.load", "image.generate", "image.unload", "chat.reload"]
    assert chat.loaded_with[2] == KV and not media.loaded
    assert trip.events[:3] == ["chat_kv_saved", "image_loaded", "chat_unloaded"]


def test_always_policy_refusal_leaves_chat_alone():
    log = Log()
    chat = FakeChat(log)
    media = ArbiterImage(log, chat, fits = False, policy = "always")
    trip = _trip(chat, media, beside_first = True)
    result = asyncio.run(trip.run())
    assert result == "Error: image generation failed: Keep multiple models loaded is set to Always"
    assert chat.resident and chat.discarded == [KV]
    assert "chat.reload" not in [e[0] for e in log]


@pytest.mark.parametrize(
    "policy, on_gpu, beside",
    [("off", True, False), ("fit", True, True), ("always", True, True), ("off", False, True)],
)
def test_tier_choice(monkeypatch, server_loop, policy, on_gpu, beside):
    """Off swaps up front; When they fit / Always and a CPU image device try beside chat first."""
    import core.inference.gpu_residency as residency
    import core.inference.media_switch_backends as backends

    log, box = Log(), {}
    _patch_adapters(monkeypatch, log, box)
    monkeypatch.setattr(residency, "current_policy", lambda: policy)
    monkeypatch.setattr(backends, "load_takes_the_gpu", lambda: on_gpu)
    seen = {}
    real = swap.RoundTrip.run

    async def spy(self):
        seen["beside"] = self.beside_first
        return await real(self)

    monkeypatch.setattr(swap.RoundTrip, "run", spy)
    if beside:
        # The fake image load asserts chat is gone; beside chat it stays, so lift that check.
        monkeypatch.setattr(FakeImage, "load", ArbiterImage.load)
        monkeypatch.setattr(FakeImage, "fits", True, raising = False)
    swap.run_in_tool(
        loop = server_loop,
        account = OWNER,
        render = None,
        cancel_event = None,
        render_limit_s = 5,
        stop_render = lambda: None,
    )
    assert seen["beside"] is beside


@pytest.mark.parametrize(
    "load_policy, on_gpu, refused",
    [
        ("never", True, True),
        ("never", False, True),
        ("beside_only", True, True),
        # A torch CPU device can still put an MLX / GPU sd.cpp load on the GPU: refused too.
        ("beside_only", False, True),
        ("bogus", False, True),
        ("any", True, False),
    ],
)
def test_the_credential_load_policy_gates_the_swap(
    monkeypatch, server_loop, load_policy, on_gpu, refused
):
    """Only a credential allowed any load may swap; a beside-only or inference-only key never does."""
    import dataclasses

    import core.inference.media_switch_backends as backends

    log, box = Log(), {}
    _patch_adapters(monkeypatch, log, box)
    monkeypatch.setattr(backends, "load_takes_the_gpu", lambda: on_gpu)
    if not on_gpu:
        monkeypatch.setattr(FakeImage, "load", ArbiterImage.load)
        monkeypatch.setattr(FakeImage, "fits", True, raising = False)
    result = swap.run_in_tool(
        loop = server_loop,
        account = dataclasses.replace(OWNER, load_policy = load_policy),
        render = None,
        cancel_event = None,
        render_limit_s = 5,
        stop_render = lambda: None,
    )
    if refused:
        assert result == swap.ERR_LOAD_POLICY and log == []
    else:
        assert result.startswith("Generated"), result


class _Engine:
    def __init__(self, loading = ()):
        self.unloads = 0
        self.loading = tuple(loading)
        self.is_loaded = False

    def unload(self):
        self.unloads += 1

    def loading_repo_ids(self):
        return self.loading


def _studio_image_unload(
    monkeypatch,
    *,
    admitted,
    status,
    loading = (),
):
    from core.inference import diffusion_engine_router as router
    from core.inference import flux3_prompt_upsampler as pup
    from core.inference import gpu_arbiter
    from core.inference import media_switch_backends as backends
    from core.inference.media_model_index import MediaModelPick

    engine = _Engine(loading)
    monkeypatch.setattr(router, "get_active_diffusion_engine", lambda: engine)
    monkeypatch.setattr(pup, "stop_for_handover", lambda: None)
    monkeypatch.setattr(gpu_arbiter, "release_if", lambda *a, **k: None)
    monkeypatch.setattr(
        backends,
        "backend_for",
        lambda owner: type("B", (), {"status": staticmethod(lambda: status)})(),
    )
    image = swap.StudioImage("unsloth", render = None)
    if admitted:
        image._admitted = (
            "unsloth/sdxl-turbo",
            MediaModelPick("unsloth/sdxl-turbo", "unsloth/sdxl-turbo"),
        )
    asyncio.run(image.unload())
    return engine.unloads


def test_cleanup_unloads_only_the_load_this_swap_admitted(monkeypatch):
    ours = {"loaded": True, "repo_id": "unsloth/sdxl-turbo"}
    other = {"loaded": True, "repo_id": "black-forest-labs/FLUX.2-klein-4B"}
    # The gated route refused the load (another account's model is generating): nothing of ours to unload.
    assert _studio_image_unload(monkeypatch, admitted = False, status = other) == 0
    # Admitted, but another model is resident or loading now: left alone.
    assert _studio_image_unload(monkeypatch, admitted = True, status = other) == 0
    assert (
        _studio_image_unload(monkeypatch, admitted = True, status = {}, loading = ("someone/else",)) == 0
    )
    # Our model resident, or our own load failed half way: unloaded.
    assert _studio_image_unload(monkeypatch, admitted = True, status = ours) == 1
    assert _studio_image_unload(monkeypatch, admitted = True, status = {"loaded": False}) == 1


def test_tool_description_unchanged_while_swap_is_off(monkeypatch):
    """With the swap off, the schema text matches the one before the swap existed."""
    from core.inference import generate_image_tool as tool

    monkeypatch.setattr(swap, "swap_enabled", lambda: False)
    off = tool.generate_image_schema({})["function"]["description"]
    assert off == (
        "Generate one image with the image model loaded in Unsloth Studio. Write the full prompt "
        "yourself from the user's request: subject, setting, style, lighting and composition. Steps "
        "and guidance follow the loaded model's own defaults; the size defaults to 1024x1024. It "
        "never loads or unloads a model."
    )
    monkeypatch.setattr(swap, "swap_enabled", lambda: True)
    on = tool.generate_image_schema({})["function"]["description"]
    assert "never loads or unloads" not in on


def test_keyless_api_access_never_swaps(monkeypatch, server_loop):
    import dataclasses

    log, box = Log(), {}
    _patch_adapters(monkeypatch, log, box)
    keyless = dataclasses.replace(OWNER, via_api_key = True, key_id = None)
    result = swap.run_in_tool(
        loop = server_loop,
        account = keyless,
        render = None,
        cancel_event = None,
        render_limit_s = 5,
        stop_render = lambda: None,
    )
    assert result == swap.ERR_LOAD_POLICY and log == []


def test_last_image_model_is_per_account(monkeypatch):
    from utils import account_context as ac

    monkeypatch.delenv(swap.SWAP_MODEL_ENV, raising = False)
    monkeypatch.setattr(swap, "_last_image_model", {})
    import utils.openai_auto_switch_settings as settings
    import core.inference.media_model_index as index

    monkeypatch.setattr(settings, "_cached_setting", lambda key, default, *a: None)
    monkeypatch.setattr(index, "available_media_model_ids", lambda task: [])
    alice = ac.AccountContext("acct-alice", "alice")
    ac.run_as(alice, swap.remember_image_model, "/home/alice/private-model")
    assert ac.run_as(alice, swap.default_image_model) == "/home/alice/private-model"
    assert swap.default_image_model() is None


def test_unresolvable_pick_is_refused_before_chat_is_evicted(monkeypatch):
    log = Log()

    class Unresolvable(FakeImage):
        async def prepare(self, name):
            log.add("image_prepare", name)
            raise swap.SwapUnavailable("Error: no downloaded image model matches 'gone/model'.")

    chat, media = FakeChat(log), Unresolvable(log)
    with pytest.raises(swap.SwapUnavailable):
        asyncio.run(_trip(chat, media).run())
    assert [e[0] for e in log] == ["image_prepare"]


def test_network_path_is_never_probed(monkeypatch):
    import core.inference.media_auto_switch as mas

    monkeypatch.setattr(mas, "_resolve_pick", lambda *a: None)
    probed = []
    monkeypatch.setattr(swap.os.path, "isfile", lambda p: probed.append(p) or True)
    image = swap.StudioImage("unsloth", render = None)
    with pytest.raises(swap.SwapUnavailable):
        asyncio.run(image.prepare("\\\\host\\share\\model"))
    assert probed == []


@pytest.mark.parametrize("stopped", [False, True])
def test_beside_load_kept_only_after_a_finished_render(stopped):
    """Beside chat, a finished render keeps the image model; a stopped one gives its load back."""
    log = Log()
    chat = FakeChat(log)
    media = FakeImage(log, block = "generate" if stopped else None)
    trip = _trip(chat, media, beside_first = True)

    async def go():
        task = asyncio.ensure_future(trip.run())
        if stopped:
            while "image.generate" not in [e[0] for e in log]:
                await asyncio.sleep(0.01)
            trip.stop()
        return await task

    result = asyncio.run(go())
    names = [e[0] for e in log]
    assert ("image.unload" in names) is stopped
    assert result == (swap.ERR_STOPPED if stopped else result) and chat.resident


def test_noop_transformers_load_preserves_restore_recipe(monkeypatch):
    from types import SimpleNamespace
    from models.inference import LoadRequest, LoadResponse
    from routes import inference

    backend = SimpleNamespace(active_model_name = "text", models = {"text": {}}, _proc = object())
    monkeypatch.setattr(inference, "_peek_inference_backend", lambda: backend)
    monkeypatch.setattr(swap, "_transformers_load", None)
    original = LoadRequest(model_path = "text", max_seq_length = 8192, gpu_ids = [1])
    sparse = LoadRequest(model_path = "text")
    sparse._advertised_id = "org/new-alias"
    loaded = LoadResponse(status = "loaded", model = "text", display_name = "Text", inference = {})
    already_loaded = loaded.model_copy(update = {"status": "already_loaded"})

    swap.remember_transformers_load(original, loaded, False)
    backend.models["text"]["parallel_slots"] = 8
    swap.remember_transformers_load(sparse, already_loaded, True)

    assert swap._transformers_load.launch.max_seq_length == 8192
    assert swap._transformers_load.launch.gpu_ids == [1]
    assert swap._transformers_load.launch.n_parallel == 8
    assert swap._transformers_load.launch._advertised_id == "org/new-alias"
    assert swap._transformers_load.extra["user_loaded"] is True

    backend._proc = object()
    swap.remember_transformers_load(sparse, already_loaded, True)
    assert swap._transformers_load is None


def test_transformers_reload_preserves_inherited_precision(monkeypatch):
    from types import SimpleNamespace
    from models.inference import LoadRequest, LoadResponse
    from routes import inference

    entry = {"load_in_4bit_requested": False}
    backend = SimpleNamespace(active_model_name = "text", models = {"text": entry}, _proc = object())
    monkeypatch.setattr(inference, "_peek_inference_backend", lambda: backend)
    monkeypatch.setattr(swap, "_transformers_load", None)
    request = LoadRequest(model_path = "text", max_seq_length = 8192)
    response = LoadResponse(status = "loaded", model = "text", display_name = "Text", inference = {})

    # The loader inherits precision on its private copy and stamps the new worker entry.
    launch = request.model_copy()
    inference._inherit_resident_load_in_4bit(backend, launch, "text")
    assert launch.load_in_4bit is False
    assert request.load_in_4bit is True
    backend._proc = object()
    backend.models["text"] = {"load_in_4bit_requested": launch.load_in_4bit}

    swap.remember_transformers_load(request, response, True)

    assert swap._transformers_load.launch.load_in_4bit is False
    assert swap._transformers_load.launch.max_seq_length == 8192


def test_transformers_recipe_drops_one_shot_admission_checks(monkeypatch):
    from types import SimpleNamespace
    from models.inference import LoadRequest, LoadResponse
    from routes import inference

    backend = SimpleNamespace(active_model_name = "text", models = {"text": {}}, _proc = object())
    monkeypatch.setattr(inference, "_peek_inference_backend", lambda: backend)
    monkeypatch.setattr(swap, "_transformers_load", None)
    request = LoadRequest(model_path = "text", expected_resident = ("old", None), require_idle = True)
    response = LoadResponse(status = "loaded", model = "text", display_name = "Text", inference = {})

    swap.remember_transformers_load(request, response, True)

    launch = swap._transformers_load.launch
    assert launch.expected_resident is None
    assert launch.require_idle is False
    assert launch.model_path == "text"


def test_image_swap_gate_is_not_a_chat_load_for_its_own_admission():
    from core.inference.gpu_residency import chat_load_in_flight
    async def check():
        acquired = asyncio.Event()

        async def other_request():
            await acquired.wait()
            return await asyncio.to_thread(chat_load_in_flight)

        unrelated = asyncio.create_task(other_request())
        async with swap._hold_swap_requests():
            acquired.set()
            assert await unrelated
            assert not await asyncio.to_thread(chat_load_in_flight)
        assert not chat_load_in_flight()

    asyncio.run(check())


def test_transformers_swap_reuses_only_the_loading_accounts_latest_token(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from core.inference import gpu_arbiter, llama_keepwarm
    from models.inference import LoadRequest, LoadResponse
    from routes import inference
    from utils.account_context import AccountContext, arun_as

    backend = SimpleNamespace(active_model_name = "text", models = {"text": {}}, _proc = object())
    backend.models["text"].update(
        is_mlx = True, mlx_preserve_dtype = True, max_seq_length_requested = 4096
    )
    backend.save_prompt_cache_for_resume = lambda abort: {"engine": "mlx"}
    monkeypatch.setattr(llama_keepwarm, "_set_kv_resume", (stashed := []).append)
    monkeypatch.setattr(inference, "_peek_inference_backend", lambda: backend)
    monkeypatch.setattr(
        inference, "get_llama_cpp_backend", lambda: SimpleNamespace(is_loaded = False)
    )
    monkeypatch.setattr(swap, "_transformers_load", None)
    monkeypatch.setattr(gpu_arbiter, "owner_account", lambda owner: None)
    reload = AsyncMock(side_effect = lambda *a, **k: stashed.append("load"))
    monkeypatch.setattr(inference, "load_model_gated", reload)
    token = "one-off-test-token"
    replacement = "replacement-test-token"
    request = LoadRequest(model_path = "text", hf_token = token, n_parallel = 2)
    response = LoadResponse(status = "loaded", model = "text", display_name = "Text", inference = {})
    response.is_mlx = True
    swap.remember_transformers_load(request, response, True)
    already_loaded = response.model_copy(update = {"status": "already_loaded"})
    chat = swap.StudioChat(OWNER.username)
    other = AccountContext("other", "other")

    async def check():
        snap = await chat.snapshot()
        assert snap.launch.hf_token is None
        assert token not in repr(snap)
        await chat.reload(snap, await chat.save_kv(snap, lambda: False))
        assert stashed == [{"engine": "mlx", "origin": "swap", "identity": ("text",)}, "load"]
        assert reload.await_args.args[0].mlx_preserve_dtype
        assert reload.await_args.args[0].max_seq_length == 4096
        assert reload.await_args.args[0].hf_token == token
        assert await arun_as(other, chat.snapshot()) is None
        with pytest.raises(swap.SwapUnavailable):
            await arun_as(other, chat.reload(snap, None))
        assert reload.await_count == 1

        async def use_other_token():
            other_request = request.model_copy(update = {"hf_token": "other-test-token"})
            swap.remember_transformers_load(other_request, already_loaded, True)

        await arun_as(other, use_other_token())
        assert (await chat.snapshot()).credential == snap.credential

        new_request = request.model_copy(update = {"hf_token": replacement})
        swap.remember_transformers_load(new_request, already_loaded, True)
        swap.remember_transformers_load(LoadRequest(model_path = "text"), already_loaded, True)
        updated = await chat.snapshot()
        assert updated.launch.hf_token is None
        assert replacement not in repr(updated)
        await chat.reload(updated, None)
        assert reload.await_args.args[0].hf_token == replacement

    asyncio.run(check())


@pytest.mark.parametrize("scenario", ["normal", "kept_video", "retry", "queued_media"])
def test_transformers_mixed_tools_then_image_only(monkeypatch, server_loop, scenario):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    from models.inference import LoadRequest, LoadResponse
    from routes import inference
    from core.inference import gpu_arbiter, gpu_residency, media_switch_backends

    log = Log()
    backend = SimpleNamespace(active_model_name = None, models = {}, _proc = None)
    monkeypatch.setattr(inference, "_peek_inference_backend", lambda: backend)
    monkeypatch.setattr(
        inference,
        "get_llama_cpp_backend",
        lambda: SimpleNamespace(is_loaded = False, is_active = False),
    )
    monkeypatch.setattr(swap, "_transformers_load", None)
    monkeypatch.setattr(gpu_arbiter, "owner_account", lambda owner: OWNER.account_id)
    monkeypatch.setattr(
        gpu_residency, "current_policy", lambda: "fit" if scenario == "kept_video" else "off"
    )
    monkeypatch.setattr(media_switch_backends, "load_takes_the_gpu", lambda: True)
    monkeypatch.setattr(swap, "_media_busy", lambda: False)
    monkeypatch.setenv(swap.SWAP_MODEL_ENV, "local/image")
    monkeypatch.setenv(swap.SWAP_ENV, "1")
    monkeypatch.setattr(media_chat_tools, "media_chat_status", lambda task: None)
    response = LoadResponse(status = "loaded", model = "text", display_name = "Text", inference = {})
    recipe = LoadRequest(model_path = "text", max_seq_length = 4096)

    def load(recipe):
        backend.active_model_name = "text"
        backend._proc = object()
        backend.models = {"text": {}}
        swap.remember_transformers_load(recipe, response, True)

    def evict(*args, **kwargs):
        backend.active_model_name = None
        backend._proc = None

    attempts = []
    load_model_gated = inference.load_model_gated

    async def bounded_restore(*args, **kwargs):
        return await asyncio.wait_for(load_model_gated(*args, **kwargs), timeout = 3)

    async def restore(recipe, request, subject, **kwargs):
        from core.inference import media_keepwarm

        attempts.append(recipe)
        assert recipe.max_seq_length == 4096
        if scenario == "kept_video":
            assert kwargs["impl_kwargs"] == {"restoring_chat_swap": True}
        if scenario == "retry" and len(attempts) == 1:
            # The failed restore claimed and released CHAT itself.
            gpu_arbiter._owner_epoch += 2
            raise RuntimeError("The Transformers worker failed to start")
        if scenario == "queued_media":
            queued = asyncio.create_task(media_keepwarm.begin_request(gpu_arbiter.DIFFUSION))
            await asyncio.sleep(0)
            if queued.done():
                queued.result()
                media_keepwarm.end_request(gpu_arbiter.DIFFUSION)
                pytest.fail("An image load was admitted before chat restored")
            queued.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await queued
        load(recipe)
        return response

    class Image(FakeImage):
        async def load(self, name, should_abort):
            if scenario == "kept_video":
                # Fit evicts the chat on the image GPU and keeps the video on GPU 1.
                evict()
            await super().load(name, should_abort)

    monkeypatch.setattr(gpu_arbiter, "acquire_for", evict)
    kept_video = {gpu_arbiter.VIDEO: frozenset({1})} if scenario == "kept_video" else {}
    monkeypatch.setattr(gpu_arbiter, "_owner", next(iter(kept_video), None))
    monkeypatch.setattr(gpu_arbiter, "_residents", kept_video)
    monkeypatch.setattr(gpu_arbiter, "_owner_epoch", 0)
    monkeypatch.setattr(inference, "_loaded_slot_ident", lambda: backend.active_model_name)
    monkeypatch.setattr(inference, "load_model_gated", bounded_restore)
    monkeypatch.setattr(inference, "_run_tracked_load_model_impl", restore)
    monkeypatch.setattr(swap, "StudioImage", lambda subject, render: Image(log))
    load(recipe)
    for enabled_tools in (["web_search", "generate_image"], ["generate_image"]):
        before = backend._proc
        assert "generate_image" in [
            tool["function"]["name"]
            for tool in media_chat_tools.offered_media_chat_tools(enabled_tools)
        ]
        result = swap.run_in_tool(
            loop = server_loop,
            account = OWNER,
            render = AsyncMock(),
            cancel_event = None,
            render_limit_s = 10,
            stop_render = lambda: None,
        )
        assert gpu_arbiter.residents() == kept_video
        assert result.startswith("Generated")
        assert backend.active_model_name == "text" and backend._proc is not before
        assert swap.chat_can_swap()
    assert len(attempts) == (3 if scenario == "retry" else 2)


def test_admitted_media_request_refuses_swap_before_eviction():
    from core.inference import media_keepwarm
    from core.inference.gpu_arbiter import DIFFUSION

    async def check():
        await media_keepwarm.begin_request(DIFFUSION)
        try:
            async with swap._hold_swap_requests():
                assert swap._media_busy()
        finally:
            media_keepwarm.end_request(DIFFUSION)

    asyncio.run(check())


def test_edit_only_generator_leaves_chat_loaded(monkeypatch):
    from core.inference import media_auto_switch, media_locality
    from core.inference.media_model_index import MediaModelPick

    pick = MediaModelPick("local/editor", "/models/editor")
    monkeypatch.setattr(media_auto_switch, "_resolve_pick", lambda *args: pick)
    monkeypatch.setattr(media_locality, "is_edit_only", lambda candidate: candidate == pick)
    events = Log()
    chat = FakeChat(events)
    trip = swap.RoundTrip(
        chat = chat, media = swap.StudioImage("unsloth", None), image_model = pick.model_id
    )
    with pytest.raises(swap.SwapUnavailable, match = "only edits images"):
        asyncio.run(trip.run())
    assert chat.resident and not events


@pytest.mark.parametrize(
    ("answer", "said"),
    [((4_000_000_000, {}), "About 4.0 GB is missing"), ((-1, {}), "not fully downloaded")],
)
def test_a_half_downloaded_generator_never_starts_a_download(monkeypatch, answer, said):
    from core.inference import media_auto_switch, media_locality
    from core.inference.media_model_index import MediaModelPick

    pick = MediaModelPick("org/model", "org/model", None, "pipeline")
    monkeypatch.setattr(media_auto_switch, "_resolve_pick", lambda *args: pick)
    monkeypatch.setattr(media_locality, "is_edit_only", lambda candidate: False)
    monkeypatch.setattr(media_locality, "cached_build", lambda *args: answer)
    events = Log()
    chat = FakeChat(events)
    trip = swap.RoundTrip(
        chat = chat, media = swap.StudioImage("unsloth", None), image_model = pick.model_id
    )
    with pytest.raises(swap.SwapUnavailable, match = said):
        asyncio.run(trip.run())
    assert chat.resident and not events


@pytest.mark.parametrize("missing", [0, None])
def test_the_swap_loads_the_build_that_is_on_disk(monkeypatch, missing):
    from core.inference import media_auto_switch, media_locality
    from core.inference.media_model_index import MediaModelPick

    pick = MediaModelPick("org/model", "org/model", None, "pipeline")
    build = {} if missing is None else {"transformer_quant": "int8"}
    monkeypatch.setattr(media_auto_switch, "_resolve_pick", lambda *args: pick)
    monkeypatch.setattr(media_locality, "is_edit_only", lambda candidate: False)
    monkeypatch.setattr(media_locality, "cached_build", lambda *args: (missing, build))
    named = {}

    async def start(owner, picked, subject, **kwargs):
        named.update(kwargs)
        raise RuntimeError("stop here")

    monkeypatch.setattr(media_auto_switch, "_start_load", start)
    with pytest.raises(RuntimeError, match = "stop here"):
        asyncio.run(swap.StudioImage("unsloth", None).load(pick.model_id, lambda: False))
    assert named == build


_FULL = {"transformer_quant": "none", "text_encoder_quant": "none"}
_AUTO = {"transformer_quant": "int8"}


@pytest.mark.parametrize(
    "gguf, build, full_missing, loaded",
    [
        (None, "full", 0, _FULL),
        (None, "full", 9, _AUTO),
        (None, None, 0, _AUTO),
        ("m-Q4_K_M.gguf", "sd_cpp", 0, {"engine": "sd_cpp"}),
        ("m-Q4_K_M.gguf", None, 0, {}),
    ],
)
def test_the_swap_loads_the_build_that_was_chosen(monkeypatch, gguf, build, full_missing, loaded):
    from core.inference import media_locality
    from core.inference.media_model_index import MediaModelPick

    def missing(_owner, _pick, **asked):
        assert asked == _FULL
        return full_missing

    monkeypatch.setattr(media_locality, "missing_download_bytes", missing)
    monkeypatch.setattr(media_locality, "cached_build", lambda *_args: (0, _AUTO))
    token = swap.request_image_build.set(build)
    try:
        assert swap._downloaded_build(MediaModelPick("org/m", "org/m", gguf, None)) == loaded
    finally:
        swap.request_image_build.reset(token)


@pytest.mark.parametrize("build, loaded", [("full", swap._FULL_BUILD), (None, {})])
def test_a_complete_pipeline_folder_keeps_the_chosen_build(monkeypatch, tmp_path, build, loaded):
    from core.inference import media_locality
    from core.inference.media_model_index import MediaModelPick

    monkeypatch.setattr(media_locality, "snapshot_load_repo", lambda *_args: None)
    token = swap.request_image_build.set(build)
    try:
        assert swap._downloaded_build(MediaModelPick("org/m", str(tmp_path), None, None)) == loaded
    finally:
        swap.request_image_build.reset(token)


def test_the_swap_load_names_its_engine(monkeypatch):
    from core.inference import media_auto_switch
    from core.inference.gpu_arbiter import DIFFUSION
    from core.inference.media_model_index import MediaModelPick
    from routes import inference

    requests = []

    async def load(request, _subject, **_kwargs):
        requests.append(request.engine)

    monkeypatch.setattr(inference, "load_diffusion_model_gated", load)
    pick = MediaModelPick("org/m", "org/m", "m-Q4_K_M.gguf", "gguf")
    asyncio.run(media_auto_switch._start_load(DIFFUSION, pick, "unsloth", engine = "sd_cpp"))
    assert requests == ["sd_cpp"]


def test_a_beside_load_with_adapters_is_not_kept():
    log = Log()
    chat, media = FakeChat(log), FakeImage(log)
    media.loras = [{"id": "style", "weight": 1.0}]
    asyncio.run(_trip(chat, media, beside_first = True).run())
    assert "image.unload" in [e[0] for e in log] and chat.resident


@pytest.mark.parametrize("loras", [None, [{"id": "style", "weight": 0.8}]])
def test_the_swap_load_names_its_adapters(monkeypatch, loras):
    from core.inference import media_auto_switch, media_locality
    from core.inference.media_model_index import MediaModelPick
    from routes import inference

    pick = MediaModelPick("local/z", "/models/z", None, "pipeline")
    monkeypatch.setattr(media_auto_switch, "_resolve_pick", lambda *args: pick)
    monkeypatch.setattr(media_locality, "is_edit_only", lambda candidate: False)
    requests = []

    async def load(request, subject, **_kwargs):
        requests.append(request)
        raise RuntimeError("stop here")

    monkeypatch.setattr(inference, "load_diffusion_model_gated", load)
    image = swap.StudioImage("unsloth", None, loras)
    with pytest.raises(RuntimeError, match = "stop here"):
        asyncio.run(image.load(pick.model_id, lambda: False))
    named = requests[0].loras
    assert (named and [spec.model_dump() for spec in named]) == loras
