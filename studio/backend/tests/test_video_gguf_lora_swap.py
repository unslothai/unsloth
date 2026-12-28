# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Another LoRA on a loaded LTX or Wan GGUF, without loading it again."""

from __future__ import annotations

import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(__file__))

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("diffusers")
pytest.importorskip("gguf")
from safetensors.torch import save_file  # noqa: E402

import test_video_gguf_lora as g  # noqa: E402
from core.inference import diffusion_memory, video_lora  # noqa: E402
from core.inference import video as vid  # noqa: E402
from test_video_gguf_lora import _defaults  # noqa: E402, F401 - a fixture

LAYERS = g._LAYERS


@pytest.fixture(autouse = True)
def ram(monkeypatch):
    from core.inference import diffusion_small_host

    held = [16_000]
    monkeypatch.setattr(diffusion_small_host, "host_ram_mib", lambda *_a: (32_000, held[0]))
    monkeypatch.setattr(video_lora, "refuse_unusable_loras", lambda *a, **k: None)
    monkeypatch.setenv(diffusion_memory.GROUP_OFFLOAD_PIN_ENV, "0")
    return held


@pytest.fixture
def lora(tmp_path):
    def make(
        name,
        rank,
        names = LAYERS,
        dtype = torch.float16,
    ):
        return g._factor_file(tmp_path, g._models("2.5")[0], name, rank, dtype, None, names)

    return make


def _net(files):
    dit, connectors = g._models("2.5")
    return g._loaded(g._pack(dit, torch.bfloat16), connectors, files)


def _backend(pipe, family = "ltx-2.5"):
    backend = g._resident(pipe)
    vars(backend._state).update(
        kind = "gguf",
        family = g._family(family),
        offload_policy = "streaming",
        device = "cpu",
        h3_residency = None,
    )
    return backend


def _same(dit, files):
    """The layers the new LoRAs leave alone are switched off; every other one is as after a load."""
    want = g._factors(_net(files).transformer)
    g._same_bits({k: v for k, v in g._factors(dit).items() if k in want}, want)
    for name, layer in dit.named_modules():
        if hasattr(layer, "lora_B"):
            assert layer.disable_adapters == (f"{name}.B" not in want)
            a, b = (getattr(layer, s)[video_lora.SIDE_BRANCH_ADAPTER] for s in ("lora_A", "lora_B"))
            assert a.out_features == b.in_features == a.weight.shape[0] == b.weight.shape[1]


@pytest.mark.parametrize("rank", [2, 3, 9])
def test_another_lora_is_what_a_load_with_it_gives(monkeypatch, lora, rank):
    one, two = lora("one", 3), lora("two", rank)
    part, small = lora("part", 4, LAYERS[1:3]), lora("small", 5, LAYERS[1:3])
    pipe = _net([(one, 1.0)])
    backend, held = _backend(pipe), g._factors(pipe.transformer)
    for files in (
        [(two, 0.7)],
        [(two, 0.7), (part, 1.2)],
        [(one, 1.0), (part, -0.5)],
        [(small, 1.0)],
        [(one, 1.0)],
        [(one, 0.4)],
    ):
        assert g._change(monkeypatch, backend, files)
        _same(pipe.transformer, files)
        assert [s["id"] for s in video_lora.baked_lora_specs(pipe)] == [
            os.path.basename(p)[:-12] for p, _w in files
        ]
        # The parameters stay the same objects: offloading and prefetch are keyed on them.
        now = g._factors(pipe.transformer)
        assert all(now[k] is held[k] for k in held)


def test_a_lora_at_strength_1_stays_in_its_file(monkeypatch, lora):
    """As after a load; nothing is written into a file, and the old one is let go."""
    one, two, three = (lora(n, r, dtype = torch.bfloat16) for n, r in zip("abc", (3, 3, 9)))
    files = {}
    for path in (one, two, three):
        with open(path, "rb") as fh:
            files[path] = fh.read()
    read, views = g.video_gguf_lora.factors, {}

    def factors(terms, dtype):
        out = read(terms, dtype)
        if len(terms) == 1 and terms[0][2] == 1:
            assert [t.data_ptr() for t in out] == [t.data_ptr() for t in terms[0][:2]]
            views.update((t.data_ptr(), t) for t in out)
        return out

    pipe = _net([(one, 1.0)])
    backend = _backend(pipe)
    dit = pipe.transformer
    # What streaming holds in RAM of a model too large to pin.
    host = {p: p.data for p in g._factors(dit).values()}
    group = types.SimpleNamespace(modules = [dit], parameters = [], buffers = [], cpu_param_dict = host)
    monkeypatch.setattr(diffusion_memory, "_offload_groups", lambda module: [group])
    monkeypatch.setattr(g.video_gguf_lora, "factors", factors)
    monkeypatch.setattr(
        "core.inference.rocm_shared_mapping.shared_mapping_wanted", lambda *a: False
    )
    for path, strength in ((two, 1.0), (three, 1.0), (one, 0.5), (two, 1.0), (two, 0.3)):
        views.clear()
        assert g._change(monkeypatch, backend, [(path, strength)])
        for p in g._factors(dit).values():
            assert host[p].data_ptr() == p.data_ptr()
            assert (p.data_ptr() in views) == (strength == 1.0)
        _same(dit, [(path, strength)])
    for path, data in files.items():
        with open(path, "rb") as fh:
            assert fh.read() == data
        if path != two:
            os.remove(path)  # Windows refuses while a tensor still sits in it
    _same(dit, [(two, 0.3)])


def test_the_card_memory_of_the_old_lora_is_given_back(monkeypatch, lora):
    from core.inference import diffusion_cuda_graph

    two, seen = [(lora("two", 2), 1.0)], []
    pipe = _net([(lora("one", 9), 1.0)])
    want, factors = g._factors(_net(two).transformer), lambda *a: g._factors(pipe.transformer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(
        diffusion_cuda_graph, "empty_cache_synced", lambda *a: seen.append(factors())
    )
    assert g._change(monkeypatch, _backend(pipe), two)
    assert len(seen) == 1  # once, when the new LoRA is in
    g._same_bits(seen[0], want)


def test_a_wan_gguf_too_but_not_with_bias_changes(monkeypatch, tmp_path):
    dit, fam = g._tiny_wan_dit(), g._family("wan2.2-ti2v-5b")
    one, two = (g._wan_file(tmp_path, dit, n, i) for i, n in enumerate(("one", "two")))
    bias, key = str(tmp_path / "bias.safetensors"), "diffusion_model.blocks.0.self_attn.q"
    lin = dit.get_submodule("blocks.0.attn1.to_q")
    state = {
        f"{key}.lora_down.weight": torch.randn(2, lin.in_features),
        f"{key}.lora_up.weight": torch.randn(lin.out_features, 2),
        f"{key}.diff_b": torch.randn(lin.out_features),
    }
    save_file(state, bias)

    def loaded(path):
        pipe = types.SimpleNamespace(transformer = g._pack(g._tiny_wan_dit()))
        specs, baked = g._asked([(path, 1.0)])
        vid.VideoBackend._bake_video_loras(pipe, baked, specs, fam = fam, packed = True)
        assert video_lora.record_packed_source(pipe, g.REQUEST, specs, [path])
        return pipe, _backend(pipe, fam.name)

    pipe, backend = loaded(one)
    want = g._factors(loaded(two)[0].transformer)
    assert g._change(monkeypatch, backend, [(two, 1.0)])
    g._same_bits(g._factors(pipe.transformer), want)
    assert not g._change(monkeypatch, backend, [(bias, 1.0)])
    g._same_bits(g._factors(pipe.transformer), want)
    assert not g._change(monkeypatch, loaded(bias)[1], [(two, 1.0)])


def test_what_still_loads_the_model(monkeypatch, lora, ram):
    from core.inference import diffusion_lora

    part, other = lora("part", 3, LAYERS[:2]), lora("other", 2, LAYERS[:1])
    big, more = lora("big", 64, LAYERS[:1]), lora("more", 2)
    pipe = _net([(part, 1.0)])
    backend = _backend(pipe)
    before = {k: v.clone() for k, v in g._factors(pipe.transformer).items()}

    def refused(path, **request):
        assert not g._change(monkeypatch, backend, [(path, 1.0)], **request)
        g._same_bits(g._factors(pipe.transformer), before)
        assert video_lora.strength_in_place(pipe)

    refused(more)
    refused(other, request = ("another.gguf",))
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_VIDEO_LORA_SWAP", "0")
        refused(other)
    with monkeypatch.context() as m:
        m.setattr(diffusion_lora, "recommended_scheduler", lambda ids: (("shift", 3.0),))
        refused(other)
    ram[0] = 1_000
    refused(big)
    ram[0], backend._state.offload_policy = 16_000, "none"
    monkeypatch.setattr(vid, "_h3_free_device_bytes", lambda device: 2 << 30)
    refused(big)
    refused(other)  # smaller, but what the old one gives back may not reach the next clip
    layer = pipe.transformer.get_submodule(LAYERS[1])
    layer.to(torch.float32)
    before.update({k: v.clone() for k, v in g._factors(pipe.transformer).items()})
    refused(other)
    layer.to(torch.bfloat16)
    monkeypatch.setattr(vid, "_h3_free_device_bytes", lambda device: 64 << 30)
    assert g._change(monkeypatch, backend, [(big, 1.0)])
    _same(pipe.transformer, [(big, 1.0)])


def test_the_full_ltx_model_keeps_the_passes_of_a_load(monkeypatch, lora):
    """Two passes with the distilled LoRA alone, one with every other selection."""
    fast, fast2 = (lora(f"ltx-2.5-distilled-lora-{r}", r) for r in (3, 5))
    style, style2 = lora("style", 3), lora("style2", 4)
    for held, upscaler, asked, stays in (
        ([(fast, 1.0)], "upscaler", [(fast2, 1.0)], True),
        ([(fast, 1.0)], "upscaler", [(style, 1.0)], False),
        ([(fast, 1.0)], "upscaler", [(fast, 1.0), (style, 1.0)], False),
        ([(style, 1.0)], None, [(style2, 1.0)], True),
        ([(style, 1.0)], None, [(fast, 1.0), (style, 1.0)], True),
        ([(style, 1.0)], None, [(fast, 1.0)], False),
    ):
        pipe = _net(held)
        vars(pipe).update(_unsloth_ltx25_dev = True, _unsloth_ltx25_upsampler = upscaler)
        assert g._change(monkeypatch, _backend(pipe), asked) == stays
        _same(pipe.transformer, asked if stays else held)


def test_the_streamed_blocks_learn_the_new_size(monkeypatch, lora):
    from core.inference import diffusion_offload_prefetch as prefetch

    pipe = _net([(lora("one", 3), 1.0)])
    dit = pipe.transformer
    streamed, resident = (
        types.SimpleNamespace(modules = [m], parameters = [], buffers = [], cpu_param_dict = {})
        for m in (dit.transformer_blocks[0], dit.proj_out)
    )
    resident._unsloth_resident_bytes = size = diffusion_memory._group_nbytes(resident)
    before = prefetch._group_nbytes(streamed)
    pf = types.SimpleNamespace(
        by_id = {1: streamed},
        nbytes = {1: before},
        window = 10_000_000,
        depth = 2,
        slot_of = {},
        disable_slots = lambda: None,
        drop_carried = lambda: 0,
    )
    monkeypatch.setattr(diffusion_memory, "_offload_groups", lambda module: [streamed, resident])
    monkeypatch.setattr(prefetch, "module_prefetcher", lambda module: pf)
    assert g._change(monkeypatch, _backend(pipe), [(lora("two", 9), 1.0)])
    after = prefetch._group_nbytes(streamed)
    assert pf.nbytes == {1: after} and pf.window == 10_000_000 + 3 * (after - before)
    assert resident._unsloth_resident_bytes == diffusion_memory._group_nbytes(resident) > size


@pytest.mark.parametrize(
    "locked, room, more, stays",
    [
        (True, 500, 400, True),
        (True, 300, 400, False),
        (True, 0, -400, True),
        (False, 0, 400, True),
        (False, 900, -100, False),
        (False, 700, -100, True),
    ],
)
def test_the_model_stays_where_a_load_would_put_it(monkeypatch, locked, room, more, stays):
    """In locked RAM a larger LoRA needs room there too; out of it, a smaller LoRA can let the model in."""
    monkeypatch.delenv(diffusion_memory.GROUP_OFFLOAD_PIN_ENV)
    copies = {"weight": types.SimpleNamespace(is_pinned = lambda: locked)}
    groups = [types.SimpleNamespace(cpu_param_dict = copies)]
    monkeypatch.setattr(diffusion_memory, "_offload_groups", lambda module: groups)
    monkeypatch.setattr(diffusion_memory, "_pin_budget_mib", lambda: room)
    monkeypatch.setattr(diffusion_memory, "_module_pin_mib", lambda module: 1_000)
    monkeypatch.setattr(diffusion_memory, "host_pinning_allowed", lambda *a: True)
    monkeypatch.setattr(diffusion_memory, "_pinned_memory_capped", lambda: False)
    pipe = types.SimpleNamespace(transformer = None)
    state = types.SimpleNamespace(offload_policy = "streaming", device = "cuda", pipe = pipe)
    assert vid._gguf_lora_fits(state, more << 20) == stays


@pytest.mark.parametrize("policy", ["none", "model"])
@pytest.mark.parametrize("more", [-2_300, 0, 400])
def test_a_nearly_full_card_loads_again(monkeypatch, policy, more):
    """On a Radeon 8060S 1.9 of the 2.3 GB between two LoRAs stayed in use after the change to the smaller one."""
    width, height = 768, 512
    family = types.SimpleNamespace(resolution_presets = [(width, height)], default_num_frames = 49)
    pipe = types.SimpleNamespace(transformer = None)
    state = types.SimpleNamespace(offload_policy = policy, device = "cuda", pipe = pipe, family = family)
    monkeypatch.setattr(diffusion_memory, "_module_weight_mib", lambda module: 9_000)
    monkeypatch.setattr(diffusion_memory, "cuda_reusable_cache_bytes", lambda device: 0)
    clip = vid.estimate_video_runtime_mib(width = width, height = height, num_frames = 49)
    need = clip + (9_000 if policy == "model" else 0) + max(more, 0)
    for free, stays in ((need, True), (need - 1, False)):
        monkeypatch.setattr(vid, "_h3_free_device_bytes", lambda device, free = free: free << 20)
        assert vid._gguf_lora_fits(state, more << 20) == stays


@pytest.mark.parametrize("policy", ["model", "streaming"])
@pytest.mark.parametrize("ranks", [(3, 64), (64, 3)])
def test_the_next_clip_is_priced_with_the_new_lora(monkeypatch, lora, policy, ranks):
    """A floor of the larger LoRA would refuse a clip that fits after a load."""
    one, two = (lora(f"r{rank}", rank) for rank in ranks)
    mib = 1 << 20
    monkeypatch.setattr(diffusion_memory, "_streamed_pin_plan", lambda *a, **k: (False, False))
    monkeypatch.setattr(vid, "_video_group_hooked", lambda module: policy == "streaming")
    # The stand-in is far below 1 MiB.
    from core.inference import diffusion_prequant

    size = diffusion_prequant.tensor_payload_bytes
    monkeypatch.setattr(diffusion_prequant, "tensor_payload_bytes", lambda t: size(t) * 1024)

    def loaded(path):
        pipe = _net([(path, 1.0)])
        pipe.components = {"transformer": pipe.transformer}
        backend = _backend(pipe)
        state = backend._state
        state.offload_policy = policy
        held, *floors = vid._gguf_lora_weights(state)
        state.vram_floor_mib, state.vram_decode_floor_mib = floors
        state.clip_room_mib = 200_000 - held // mib
        return backend, state

    monkeypatch.setattr(vid, "_gguf_lora_fits", lambda state, more: True)
    backend, state = loaded(one)
    want = loaded(two)[1]
    assert state.vram_floor_mib != want.vram_floor_mib
    assert g._change(monkeypatch, backend, [(two, 1.0)])
    for name in ("vram_floor_mib", "vram_decode_floor_mib"):
        assert getattr(state, name) == getattr(want, name)
    assert abs(state.clip_room_mib - want.clip_room_mib) <= 1


def test_the_room_beside_a_staged_model_follows_the_lora(monkeypatch):
    clip = vid._default_clip_mib(g._family("ltx-2.5"))
    state = types.SimpleNamespace(family = g._family("ltx-2.5"), clip_room_mib = clip + 5_000)
    monkeypatch.setattr(vid, "_gguf_lora_weights", lambda state: (7_000 << 20, None, None))
    vid._reprice_clips(state, (4_000 << 20, None, None))
    assert state.clip_room_mib == clip + 2_000
    vid._reprice_clips(state, (0, None, None))
    assert state.clip_room_mib == clip  # a load never goes below the default clip


@pytest.mark.parametrize("at", [0, 2])
def test_an_error_in_the_middle_ends_in_a_load(monkeypatch, lora, at):
    pipe = _net([(lora("one", 3), 1.0)])
    backend, read, calls = _backend(pipe), g.video_gguf_lora.factors, []

    def factors(*args):
        calls.append(1)
        if len(calls) > at:
            raise MemoryError("no RAM")
        return read(*args)

    monkeypatch.setattr(g.video_gguf_lora, "factors", factors)
    assert not g._change(monkeypatch, backend, [(lora("two", 9), 1.0)])
    assert len(calls) == at + 1
    layers = [m for m in pipe.transformer.modules() if hasattr(m, "lora_B")]
    assert layers and all(m.disable_adapters for m in layers)
    assert not video_lora.baked_lora_specs(pipe) and not video_lora.strength_in_place(pipe)


def test_a_lora_on_the_text_connectors_loads_again(monkeypatch, tmp_path, lora):
    pipe = _net([(lora("one", 3), 1.0)])
    name, layer = next(
        (n, m) for n, m in pipe.connectors.named_modules() if isinstance(m, torch.nn.Linear)
    )
    dit = pipe.transformer.get_submodule(LAYERS[0])
    state = {
        f"transformer.connectors.{name}.lora_A.weight": torch.randn(2, layer.in_features),
        f"transformer.connectors.{name}.lora_B.weight": torch.randn(layer.out_features, 2),
        f"transformer.{LAYERS[0]}.lora_A.weight": torch.randn(2, dit.in_features),
        f"transformer.{LAYERS[0]}.lora_B.weight": torch.randn(dit.out_features, 2),
    }
    path = str(tmp_path / "connectors.safetensors")
    save_file(state, path)
    before = {k: v.clone() for k, v in g._factors(pipe.transformer).items()}
    assert not g._change(monkeypatch, _backend(pipe), [(path, 1.0)])
    g._same_bits(g._factors(pipe.transformer), before)
