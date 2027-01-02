# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import time
from types import SimpleNamespace

import pytest

import routes.inference as inf
from core.inference import (
    ensure_model,
    media_switch_backends,
    sd_cpp_args,
    torch_free,
    video,
    video_sd_cpp,
)
from core.inference.load_policy import LoadPolicy
from core.inference.torch_free import TORCH_REQUIRED_MSG
from studio_mcp import loading, model_downloads
from studio_mcp.outputs import DownloadRef, LoadResult
from utils import hardware
from utils.account_context import OWNER

from . import test_studio_tools_chat as chat_tools
from .test_one_model_at_a_time_without_torch import MACHINES, ON_A_GPU, PICKS
from .test_one_model_at_a_time_without_torch import studio as pc  # noqa: F401
from .test_studio_tools_chat import (  # noqa: F401
    isolated_auth,
    server_loop,
    studio_home,
)

START = model_downloads.start
H3 = ("unsloth/MiniMax-H3-GGUF", "minimax_h3_fl2va-Q4_K_M.gguf")
SPEC = SimpleNamespace(name = "torch")
pytestmark = pytest.mark.usefixtures("isolated_auth", "studio_home", "server_loop")


@pytest.fixture
def ask(monkeypatch):
    began = []

    async def download(*_a, model, kind, **_k):
        began.append(model)
        return DownloadRef(kind = kind, model = model, status = "completed")

    async def load(*_a, kind, model, **_k):
        return LoadResult(kind = kind, model = model, loaded = True)

    monkeypatch.setattr(model_downloads, "start", download)
    monkeypatch.setattr(loading, "load_media", load)
    monkeypatch.setattr(ensure_model, "current_load_policy", lambda: LoadPolicy.BESIDE_ONLY)
    models = [{"id": repo, "kind": kind} for kind, (repo, _name) in [*PICKS.items(), ("video", H3)]]
    models += [{"id": chat_tools.FLUX, "kind": "image"}]
    variants = [
        {"quant": quant, "filename": H3[1].replace("Q4_K_M", quant)}
        for quant in ("Q4_K_M", "Q3_K_XL")
    ]
    needs_torch = {"entries": [], "incompatible_reason": TORCH_REQUIRED_MSG}
    routes = {
        **chat_tools.CATALOG,
        ("GET", "/api/inference/media/catalog"): {"models": models},
        ("POST", "/api/inference/images/download-plan"): needs_torch,
        ("GET", "/api/hub/gguf-variants"): {"default_variant": "Q4_K_M", "variants": variants},
    }
    chat_tools.studio(monkeypatch, routes)

    def call(kind):
        picked = {"model": PICKS[kind][0]}
        said = [chat_tools.bridge(OWNER, tool, picked) for tool in ("load_model", "download_model")]
        return " ".join(said), began

    return call


@pytest.mark.parametrize("kind", PICKS)
@pytest.mark.parametrize("name", MACHINES)
def test_off_is_answered_before_the_download_as_the_load_answers_after_it(pc, ask, name, kind):
    pc.machine(name)
    pc.mode("off")
    assert pc.load("chat").status_code == 200
    said, began = ask(kind)
    after = pc.load(kind)
    if name in ON_A_GPU:
        assert began == [] and said.count("set it to When they fit") == 2, said
        assert after.status_code == 403 and pc.loaded() == {"chat"}
    else:
        assert began == [PICKS[kind][0]] * 2, said
        assert after.status_code == 200 and pc.loaded() == {"chat", kind}


@pytest.mark.parametrize("kind", PICKS)
@pytest.mark.parametrize("mode, chat", [("off", False), ("fit", True)])
def test_nothing_to_unload_or_when_they_fit_still_downloads(pc, ask, kind, mode, chat):
    pc.machine("windows-cuda")
    pc.memory(60_000)
    pc.mode(mode)
    if chat:
        assert pc.load("chat").status_code == 200
    assert ask(kind)[1] == [PICKS[kind][0]] * 2
    assert pc.load(kind).status_code == 200


@pytest.mark.parametrize("mode", ["off", "fit", "always"])
@pytest.mark.parametrize("torch", ["absent", "cpu"])
@pytest.mark.parametrize("name", MACHINES)
def test_a_video_model_without_a_size_is_answered_as_the_load_answers(
    pc, ask, monkeypatch, name, torch, mode
):
    monkeypatch.setitem(PICKS, "video", H3)
    pc.machine(name)
    pc.memory(200_000)
    pc.mode(mode)
    if torch == "cpu":
        monkeypatch.setattr(torch_free, "_torch_spec", lambda: SPEC)
        monkeypatch.setattr(sd_cpp_args, "torch_spec", lambda: SPEC)
    assert pc.load("chat").status_code == 200
    said, began = ask("video")
    after = pc.load("video")
    # Beside a CPU PyTorch the route gives this model only a Vulkan card.
    cards = {"windows-vulkan", "linux-vulkan"}
    if torch == "absent":
        cards |= {"windows-cuda", "linux-cuda", "mac-metal"}
    if name in cards:
        assert began == [] and said.count("load it on the Video page") == 2, said
        assert "When they fit" not in said
        assert after.status_code in (403, 409) and pc.loaded() == {"chat"}
    else:
        assert began == [H3[0]] * 2, said
        assert after.status_code == 200, after.text


@pytest.mark.parametrize("mode", ["off", "fit", "always"])
@pytest.mark.parametrize("name", ["windows-cuda", "linux-vulkan", "mac-metal"])
def test_a_video_model_without_a_size_downloads_without_a_chat_model(
    pc, ask, monkeypatch, name, mode
):
    monkeypatch.setitem(PICKS, "video", H3)
    pc.machine(name)
    pc.mode(mode)
    assert ask("video")[1] == [H3[0]] * 2
    assert pc.load("video").status_code == 200


def test_always_downloads_beside_a_chat_claim_that_holds_nothing(pc, ask, monkeypatch):
    monkeypatch.setitem(PICKS, "video", H3)
    pc.machine("windows-cuda")
    pc.memory(200_000)
    pc.mode("always")
    assert pc.load("chat").status_code == 200
    inf._llama_cpp_backend.up = False
    assert ask("video")[1] == [H3[0]] * 2
    assert pc.load("video").status_code == 200


@pytest.mark.parametrize("model", [f"{H3[0]}:Q3_K_XL", H3[0].lower(), H3[0].split("/")[1]])
def test_other_spellings_of_the_model_are_refused_too(pc, ask, monkeypatch, model):
    monkeypatch.setitem(PICKS, "video", (model, H3[1]))
    pc.machine("windows-cuda")
    pc.mode("fit")
    assert pc.load("chat").status_code == 200
    said, began = ask("video")
    assert began == [] and said.count("load it on the Video page") == 2, said


@pytest.mark.parametrize("mode", ["off", "fit", "always"])
@pytest.mark.parametrize("quant, downloads", [("Q3_K_XL", 2), ("Q4_K_M", 0)])
def test_a_file_the_route_keeps_on_the_processor_still_downloads(
    pc, ask, monkeypatch, quant, downloads, mode
):
    """A Radeon PC that ran out of RAM with one file loads that file on the processor."""
    name = H3[1].replace("Q4_K_M", quant)
    monkeypatch.setattr(
        video,
        "_h3_vulkan_ram_short",
        {H3[1].replace("Q4_K_M", "Q3_K_XL"): video._H3VulkanShort(0, 0, 1 << 62)},
    )
    monkeypatch.setitem(PICKS, "video", (f"{H3[0]}:{quant}", name))
    pc.machine("linux-vulkan")
    pc.memory(200_000)
    pc.mode(mode)
    assert pc.load("chat").status_code == 200
    said, began = ask("video")
    assert len(began) == downloads, said
    monkeypatch.setitem(PICKS, "video", (H3[0], name))
    assert (pc.load("video").status_code == 200) is bool(downloads)


def test_an_error_in_the_check_leaves_the_decision_to_the_load(pc, ask, monkeypatch):
    def broken(*_a, **_k):
        raise RuntimeError("no driver")

    monkeypatch.setitem(PICKS, "video", H3)
    pc.machine("windows-cuda")
    pc.mode("fit")
    assert pc.load("chat").status_code == 200
    monkeypatch.setattr(video_sd_cpp, "h3_target", broken)
    assert ask("video")[1] == [H3[0]] * 2


def test_a_model_that_needs_pytorch_is_not_answered_with_a_setting(pc, ask, monkeypatch):
    monkeypatch.setitem(PICKS, "image", (chat_tools.FLUX, None))
    monkeypatch.setattr(model_downloads, "start", START)
    pc.machine("windows-cuda")
    pc.mode("off")
    assert pc.load("chat").status_code == 200
    said, _began = ask("image")
    assert said.count("needs PyTorch") == 2 and "When they fit" not in said, said


def test_with_two_cards_the_load_decides(pc, ask, monkeypatch):
    monkeypatch.setitem(PICKS, "video", H3)
    monkeypatch.setattr(hardware, "get_visible_gpu_count", lambda: 2)
    pc.machine("windows-cuda")
    pc.memory(200_000)
    pc.mode("fit")
    assert pc.load("chat").status_code == 200
    assert ask("video")[1] == [H3[0]] * 2


@pytest.mark.parametrize("name", MACHINES)
def test_an_automatic_switch_waits_for_the_chat_answer_on_the_chip(pc, monkeypatch, name):
    pc.machine(name)
    monkeypatch.setattr(media_switch_backends, "chat_busy", lambda *_a: True)
    now = time.monotonic()
    ready = asyncio.run(
        media_switch_backends.drain(
            "diffusion", pc.media["image"], now, probe_deadline = now + 60, kind = "image"
        )
    )
    assert ready is (name not in ON_A_GPU)
