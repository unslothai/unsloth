# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A PC too short of RAM to page-lock the LTX-2 text connectors streams them from their file, not from the card."""

import types

import pytest

torch = pytest.importorskip("torch")
connectors_mod = pytest.importorskip("diffusers.pipelines.ltx2.connectors")
pytest.importorskip("diffusers.hooks")

import core.inference.diffusion_memory as dm  # noqa: E402
from core.inference import video_ltx25 as v25  # noqa: E402
from core.inference.video_load_host_ram import weights_in_file  # noqa: E402
from core.inference.video_lora import LORAS_BAKED_ATTR  # noqa: E402

from .test_video_run_once_companions import _linear, _Recorded, _stub_streaming  # noqa: E402


@pytest.fixture(autouse = True)
def _nvidia(monkeypatch):
    import core.inference.rocm_bf16 as rocm

    monkeypatch.setattr(rocm, "is_rocm_torch", lambda *_a: False)
    monkeypatch.delenv("UNSLOTH_VIDEO_COMPANIONS_FROM_FILE", raising = False)
    monkeypatch.delenv("UNSLOTH_VIDEO_STREAM_RUN_ONCE_COMPANIONS", raising = False)


def _connectors(folder = None):
    torch.manual_seed(0)
    module = connectors_mod.LTX2TextConnectors(
        caption_channels = 8,
        text_proj_in_factor = 3,
        video_connector_num_attention_heads = 2,
        video_connector_attention_head_dim = 32,
        video_connector_num_layers = 2,
        video_connector_num_learnable_registers = 16,
        audio_connector_num_attention_heads = 2,
        audio_connector_attention_head_dim = 32,
        audio_connector_num_layers = 1,
        audio_connector_num_learnable_registers = 16,
        per_modality_projections = True,
        video_hidden_dim = 64,
        audio_hidden_dim = 64,
    ).to(torch.bfloat16)
    if folder is not None:
        module.save_pretrained(folder)
        module = type(module).from_pretrained(folder, torch_dtype = torch.bfloat16)
    return module.eval()


def _run(module):
    g = torch.Generator().manual_seed(1)
    embeds = torch.randn(1, 32, 24, generator = g).to(torch.bfloat16)
    mask = torch.zeros(1, 32, dtype = torch.long)
    mask[:, -20:] = 1
    with torch.inference_mode():
        return [t.clone() for t in module(embeds, mask)]


def _pipe(connectors):
    dit = torch.nn.Module()
    dit.blocks = torch.nn.ModuleList([_linear(2) for _ in range(4)])
    vae = _Recorded(_linear(3))
    moved = []
    connectors.to = lambda *a, **_k: moved.append(a) or connectors
    return types.SimpleNamespace(
        transformer = dit,
        connectors = connectors,
        vae = vae,
        moved = moved,
        components = {"transformer": dit, "connectors": connectors, "vae": vae},
    )


def test_weights_in_file_tells_a_file_view_from_ram(tmp_path):
    mapped = _connectors(tmp_path / "connectors")
    assert weights_in_file(mapped)
    assert not weights_in_file(_connectors())
    for p in mapped.parameters():
        p.data = p.data.clone()
    assert not weights_in_file(mapped)


@pytest.mark.parametrize("tier", ["streaming", "group"])
@pytest.mark.parametrize("why", ["file", "RAM", "LoRA", "switch", "ROCm"])
def test_short_ram_streams_the_connectors_from_their_file(monkeypatch, tmp_path, tier, why):
    calls = _stub_streaming(monkeypatch, 9)  # the 8 MiB denoiser pins, the connectors would not
    pipe = _pipe(_connectors(None if why == "RAM" else tmp_path / "connectors"))
    if why == "LoRA":
        setattr(pipe.connectors, LORAS_BAKED_ATTR, True)
    elif why == "switch":
        monkeypatch.setenv("UNSLOTH_VIDEO_COMPANIONS_FROM_FILE", "0")
    elif why == "ROCm":
        monkeypatch.setattr("core.inference.rocm_bf16.is_rocm_torch", lambda *_a: True)
    monkeypatch.setattr(dm, "_run_once_companions_pin", lambda *_a: False)
    if tier == "streaming":
        dm._apply_streaming_offload(pipe, "cuda", None)
    else:
        assert dm._apply_group_offload(pipe, "cuda", None, stream_text_encoders = True)
    hooked = {id(m): (kind, low) for m, kind, low in calls}
    if why == "file":
        assert hooked[id(pipe.connectors)] == ("leaf_level", True)
        assert not pipe.moved
    else:
        assert id(pipe.connectors) not in hooked
        assert pipe.moved


def test_each_call_uses_a_copy_and_goes_back_to_the_file(monkeypatch, tmp_path):
    from diffusers.hooks.group_offloading import ModuleGroup

    copies = []

    def onload(self):  # a stand-in for the card: a copy elsewhere
        for sub in self.modules:
            for p in sub.parameters():
                p.data = p.data.clone()
                copies.append(p.data.data_ptr())

    def copy_back(self):
        for sub in self.modules:
            for p in sub.parameters():
                p.data = p.data.clone()

    module = _connectors(tmp_path / "connectors")
    want = _run(module)
    home = {name: t.data_ptr() for name, t in module.named_parameters()}
    monkeypatch.setattr(ModuleGroup, "onload_", onload)
    monkeypatch.setattr(ModuleGroup, "offload_", lambda self: None)
    assert dm._stream_companion_unpinned(module, "cpu")
    monkeypatch.setattr(ModuleGroup, "offload_", copy_back)
    for _ in range(2):
        copies.clear()
        got = _run(module)
        assert all(torch.equal(a, b) for a, b in zip(want, got))
        assert copies and not set(copies) & set(home.values())
        assert {name: t.data_ptr() for name, t in module.named_parameters()} == home
    assert weights_in_file(module)


def test_the_log_says_why_a_companion_stays_on_the_card(monkeypatch):
    """LTX-2.5 on a 16 GB PC: 6,051 MiB of connectors, 4,096 MiB kept free."""
    big = types.SimpleNamespace(shape = (6051 << 19,), dtype = torch.bfloat16)
    big.numel, big.element_size = lambda: 6051 << 19, lambda: 2
    holder = torch.nn.Module()
    monkeypatch.setattr(dm, "_mapped_denoiser_mib", lambda _p: 0)
    monkeypatch.setattr(dm, "_host_ram_capacity_mib", lambda: 15278)
    monkeypatch.setattr(dm, "_windows_commit_headroom_mib", lambda: None)
    monkeypatch.setattr(dm, "_allocatable_host_memory_mib", lambda _k = 0: 9900)
    lines = []
    monkeypatch.setattr(
        v25, "logger", types.SimpleNamespace(info = lambda text, *args: lines.append(text % args))
    )
    assert v25._park_host_copy(holder, [({}, "weight", big)], None, "connectors") is None
    text = " ".join(lines)
    assert all(part in text for part in ("connectors (6051 MiB)", "4096 MiB", "9900 MiB")), text


def test_studios_own_load_leaves_the_connectors_in_their_file(tmp_path):
    """Windows too: a card with its own memory maps the shards of a diffusers folder."""
    from core.inference.safetensors_pread import pread_safetensors

    folder = tmp_path / "connectors"
    _connectors(folder)
    with pread_safetensors(convert_to = torch.bfloat16):
        module = connectors_mod.LTX2TextConnectors.from_pretrained(
            folder, torch_dtype = torch.bfloat16
        )
    assert weights_in_file(module)


@pytest.mark.parametrize(
    "card_mib, other_mib, budget_mib", [(12005, 5120, 9657), (16007, 9216, 13659)]
)
@pytest.mark.parametrize("on_card_mib, want", [(6051, "cpu"), (0, "cuda:0")])
def test_another_program_on_the_card_leaves_room_for_a_new_prompt(
    monkeypatch, card_mib, other_mib, budget_mib, on_card_mib, want
):
    """LTX-2.5's sizes: 6,476 MiB to stream the encoder with room to spare, 2,508 MiB to stream it at all."""
    from core.inference import video_ltx25_te_worker as worker

    server_mib = 1041 + 247 + on_card_mib
    free = max(0, card_mib - other_mib - server_mib - 420)
    monkeypatch.setattr(dm, "cuda_mem_get_info", lambda _d: (free << 20, card_mib << 20))
    monkeypatch.setattr(worker, "_weights_mib", lambda _m: 12424)
    monkeypatch.setattr(worker, "_stream_parts", lambda _m: ([], [], []))
    monkeypatch.setattr(worker, "_stream_need_mib", lambda _p: 6476)
    monkeypatch.setattr(worker, "_stream_fit_need_mib", lambda _p: 2508)
    monkeypatch.setattr(worker, "_hold_embedding_on_host", lambda *_a: None)
    config = {"device": "cuda:0", "resident": False, "budget_mib": budget_mib}
    assert worker._encode_plan(config, None, server_mib)[0] == want
