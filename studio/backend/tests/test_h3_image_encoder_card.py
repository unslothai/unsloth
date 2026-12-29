# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import copy
import shutil
import sys
import threading
import types
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
for _p in (_BACKEND, _BACKEND / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
pytest.importorskip("transformers")

from core.inference import diffusion_minimax_h3_image as h3i  # noqa: E402
from core.inference import diffusion_minimax_h3_image_cards as cards  # noqa: E402
from core.inference import diffusion_multigpu as mg  # noqa: E402

# Kaggle 2x T4, as its server log planned it
T4 = {
    "vram_gb": 15.53,
    "host_gb": 30.2,
    "dit_gb": 21.9,
    "width": 2048,
    "height": 2048,
    "forced": None,
    "inflight": 2,
    "h2d_gib_s": 9.9,
    "block_tops": 38.0,
    "park": None,
    "te_mapped": True,
}
TE_GB = h3i.H3_IMAGE_TE_INT8_GB
CUDA = types.SimpleNamespace(type = "cuda", index = 0)


class _CardScope(contextlib.nullcontext):
    """A class: on a machine with a card torch asks isinstance(x, torch.cuda.device)."""

    def __init__(self, _device):
        super().__init__()


def _probe(
    ordinal,
    free,
    total = 15360,
    util = 0,
):
    return mg.DeviceProbe(ordinal, "Tesla T4", total, free, util)


@pytest.fixture
def two_t4(monkeypatch):
    monkeypatch.delenv(cards.ENCODER_CARD_ENV, raising = False)
    state = {"probes": {0: _probe(0, 14900), 1: _probe(1, 14900)}}
    selection = mg.MultiGpuSelection(0, (1,), automatic = True)
    monkeypatch.setattr(mg, "current_selection", lambda: selection)
    monkeypatch.setattr(mg, "_rocm_torch", lambda: False)
    monkeypatch.setattr(mg, "secondary_below_primary", lambda o: False)
    monkeypatch.setattr(mg, "probe_devices", lambda o: state["probes"])
    monkeypatch.setattr(mg, "encoder_card_limit_mib", lambda o: state["probes"][o].free_mib - 1200)
    return state


def test_two_t4_keep_the_encoder_and_more_dit_blocks(two_t4):
    one = h3i.plan_placement(te_gb = TE_GB, **T4)
    assert one.te_mapped and not one.te_kept_on_host and one.te_card is None
    two = cards.plan_with_encoder_card(one, TE_GB, T4, CUDA)
    assert two.te_card == 1 and two.placement == h3i.PLACE_STREAM
    assert two.as_dict()["te_card"] == 1 and "te_card" not in one.as_dict()
    assert two.te_resident_layers >= 15
    assert two.dit_resident_blocks >= one.dit_resident_blocks + 6
    layer = (TE_GB - h3i.TE_TOP_GB) / 50
    dit_host = two.block_gb * (50 - two.dit_resident_blocks)
    assert dit_host + layer * (50 - two.te_resident_layers) < T4["host_gb"]
    held = h3i.TE_TOP_GB + layer * (two.te_resident_layers + T4["inflight"])
    assert held + cards.CARD_WORKING_GB <= (14900 - 1200) * 2**20 / 1e9


@pytest.mark.parametrize("vram, host", [(11.5, 48.0), (15.53, 46.5), (23.5, 37.0)])
def test_ram_that_fits_the_encoder_only_beside_a_second_card_still_defers_it(two_t4, vram, host):
    args = dict(T4, vram_gb = vram, host_gb = host)
    one = h3i.plan_placement(te_gb = TE_GB, **args)
    two = cards.plan_with_encoder_card(one, TE_GB, args, CUDA)
    assert not one.te_kept_on_host and two.te_card == 1
    # kept on the host would load it eagerly, onto the first card
    assert two.te_mapped and not two.te_kept_on_host


def test_one_card_plans_do_not_change(two_t4, monkeypatch):
    one = h3i.plan_placement(te_gb = TE_GB, **T4)
    roomy = h3i.plan_placement(te_gb = TE_GB, **dict(T4, host_gb = 64.0))
    assert roomy.te_kept_on_host
    assert cards.plan_with_encoder_card(roomy, TE_GB, T4, CUDA) is roomy
    assert cards.plan_with_encoder_card(one, TE_GB, dict(T4, forced = "stream"), CUDA) is one
    two_t4["probes"][1] = _probe(1, 9000)  # another program holds memory there
    assert cards.plan_with_encoder_card(one, TE_GB, T4, CUDA) is one
    two_t4["probes"][1] = _probe(1, 14900, util = 90)
    assert cards.plan_with_encoder_card(one, TE_GB, T4, CUDA) is one
    two_t4["probes"][1] = _probe(1, 14900)
    monkeypatch.setenv(cards.ENCODER_CARD_ENV, "0")
    assert cards.plan_with_encoder_card(one, TE_GB, T4, CUDA) is one
    monkeypatch.delenv(cards.ENCODER_CARD_ENV)
    # A host left under 4 GiB keeps the one-card path; 1 GB more RAM does not.
    two = cards.plan_with_encoder_card(one, TE_GB, T4, CUDA)
    edge = two.host_need_gb - 4.0 + cards.HOST_FLOOR_GB
    for host, card in ((edge - 0.1, None), (edge + 0.9, 1)):
        low = dict(T4, host_gb = host)
        plan = h3i.plan_placement(te_gb = TE_GB, **dict(low, host_gb = max(host, one.host_need_gb)))
        assert cards.plan_with_encoder_card(plan, TE_GB, low, CUDA).te_card == card
    monkeypatch.setattr(mg, "current_selection", lambda: None)
    assert cards.plan_with_encoder_card(one, TE_GB, T4, CUDA) is one


@pytest.fixture(scope = "module")
def release(tmp_path_factory):
    import _minimax_h3_image_tiny as tiny

    root = tmp_path_factory.mktemp("h3img_card")
    ref = tiny.make_tiny_release(root / "rel")
    te = tiny.make_text_encoder(ref["tokenizer"])
    rel = root / "no_te"
    shutil.copytree(root / "rel", rel, ignore = shutil.ignore_patterns("text_encoder"))
    return rel, te


def _load(
    release,
    monkeypatch,
    card,
    layers = 2,
):
    """card: the encoder has a (faked, CPU) second card."""
    rel, te = release
    real_plan = h3i.plan_placement
    built = []

    def plan(**kw):
        out = real_plan(**kw)
        out.placement, out.te_kept_on_host = h3i.PLACE_STREAM, False
        out.dit_resident_blocks, out.te_resident_layers = 1, layers if card else 0
        out.te_card, out.block_gb = 1 if card else None, 0.4
        return out

    def build(scheme, **kw):
        built.append(copy.deepcopy(te))
        return built[-1], "int8"

    monkeypatch.setattr(h3i, "plan_placement", plan)
    monkeypatch.setattr(h3i, "load_h3_image_text_encoder", build)
    monkeypatch.setattr(
        h3i.MiniMaxH3ImagePipeline,
        "_encoder_card",
        lambda self: torch.device("cpu") if self._unsloth_h3_plan.te_card is not None else None,
    )
    monkeypatch.setattr(torch.cuda, "device", _CardScope)
    # the free RAM of the machine that runs the tests decides nothing here
    monkeypatch.setattr(h3i, "_host_available_gb", lambda: 64.0)
    pipe = h3i.load_minimax_h3_image_pipeline(str(rel), device = "cpu", text_encoder_quant = "int8")
    assert pipe.text_encoder is None and not built  # loaded at the first prompt, as on one card
    return pipe, built


def _latents(pipe, prompt):
    gen = torch.Generator("cpu").manual_seed(3)
    out = pipe(prompt = prompt, height = 256, width = 256, generator = gen, output_type = "latent")
    return out.images[0]


def test_the_encoder_is_built_once_and_renders_the_same(release, monkeypatch):
    with monkeypatch.context() as m:
        pipe, built = _load(release, m, card = False)
        want = [_latents(pipe, p) for p in ("a red bicycle", "two cats")]
        assert len(built) == 2 and pipe.text_encoder is None
        pipe.release()
    pipe, built = _load(release, monkeypatch, card = True)
    got = [_latents(pipe, p) for p in ("a red bicycle", "two cats")]
    # Off the pipe between prompts: the prompt cache keys on pipe.text_encoder.
    assert len(built) == 1 and pipe._unsloth_h3_te_kept is built[0] and pipe.text_encoder is None
    assert all(torch.equal(a, b) for a, b in zip(want, got))
    roles = [getattr(s, "_unsloth_role", None) for s in pipe._unsloth_h3_streamers]
    assert roles.count("text_encoder") == 1
    pipe.release()
    assert pipe._unsloth_h3_te_kept is None and not pipe._unsloth_h3_streamers
    assert all(p.numel() == 0 for p in built[0].parameters())


def test_out_of_memory_on_the_second_card_gives_layers_back_then_leaves_it(release, monkeypatch):
    pipe, built = _load(release, monkeypatch, card = True, layers = 12)
    real = h3i.qwen3vl_hidden_state
    fails = [2]

    def flaky(*a, **k):
        if fails[0]:
            fails[0] -= 1
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real(*a, **k)

    monkeypatch.setattr(h3i, "qwen3vl_hidden_state", flaky)
    forgotten = []
    monkeypatch.setattr("core.inference.media_load_ids.forget_key", forgotten.append)
    _latents(pipe, "a red bicycle")
    assert set(forgotten) == {"diffusion"}
    plan = pipe._unsloth_h3_plan
    assert len(built) == 3 and plan.te_card is None and plan.dit_resident_blocks == 0
    assert pipe.text_encoder is None
    pipe.release()


def test_stop_while_the_encoder_loads_leaves_nothing_behind(release, monkeypatch):
    pipe, built = _load(release, monkeypatch, card = True)
    cancel = threading.Event()
    cancel.set()
    with h3i.deferred_te_stop_scope(cancel):
        with pytest.raises(RuntimeError):
            pipe._unsloth_h3_te_loader()
    assert pipe.text_encoder is None
    assert all(p.numel() == 0 for p in built[0].parameters())
    _latents(pipe, "a red bicycle")
    assert len(built) == 2
    pipe.release()


def test_streamed_layers_keep_host_copies_down_to_the_floor(monkeypatch):
    from core.inference import diffusion_memory

    assert cards.host_copies([10**9] * 9, None) == 0
    assert cards.host_copies([10**9] * 9, cards.HOST_FLOOR_GB + 4.5) == 4
    assert cards.host_copies([10**9] * 9, 1.0) == 0
    layers = torch.nn.ModuleList([torch.nn.Linear(64, 64) for _ in range(6)])
    before = [layer.weight.data_ptr() for layer in layers]
    size = h3i._module_host_bytes(layers[0])

    def available():
        copied = sum(layer.weight.data_ptr() != old for layer, old in zip(layers, before))
        return cards.HOST_FLOOR_GB + (3.5 - copied) * size / 1e9

    monkeypatch.setattr(h3i, "_host_available_gb", available)
    monkeypatch.setattr(diffusion_memory, "_pin_budget_mib", lambda: 0)
    pipe = types.SimpleNamespace(_unsloth_h3_streamers = [])
    x = torch.randn(2, 64)
    want = x
    for layer in layers:
        want = layer(want)
    streamer = cards.stream_encoder_layers(pipe, layers, layers, "cpu", 1, None)
    moved = [layer.weight.data_ptr() != old for layer, old in zip(layers, before)]
    assert moved == [False, True, True, True, False, False]
    got = x
    for layer in layers:
        got = layer(got)
    assert torch.equal(got, want) and pipe._unsloth_h3_streamers == [streamer]
    streamer.remove()


def test_copies_stop_when_another_program_takes_the_memory(monkeypatch):
    from core.inference import diffusion_memory, diffusion_offload_prefetch

    layers = torch.nn.ModuleList([torch.nn.Linear(64, 64) for _ in range(9)])
    size = h3i._module_host_bytes(layers[0])
    room = [100, 100, 3, 2, 0]  # layers that fit: the plan, then before each copy
    monkeypatch.setattr(
        h3i,
        "_host_available_gb",
        lambda: cards.HOST_FLOOR_GB
        + ((room.pop(0) if len(room) > 1 else room[0]) + 0.5) * size / 1e9,
    )
    monkeypatch.setattr(h3i, "te_partial_pin_enabled", lambda: True)
    monkeypatch.setattr(h3i, "partial_pin_count", lambda sizes, budget: 5)
    monkeypatch.setattr(diffusion_memory, "_pin_budget_mib", lambda: 10**6)
    pinned = []

    def pin(_owner, part, _device, resident, *, keep_going, **_k):
        for layer in list(part)[resident:]:
            if not keep_going(layer):
                break
            pinned.append(layer)
        return types.SimpleNamespace(streamed = len(pinned), remove = lambda: None)

    monkeypatch.setattr(diffusion_offload_prefetch, "stream_module_list", pin)
    before = [layer.weight.data_ptr() for layer in layers]
    pipe = types.SimpleNamespace(_unsloth_h3_streamers = [])
    streamer = cards.stream_encoder_layers(pipe, layers, layers, "cpu", 1, None)
    # Three of five planned pins, then no plain copy: the rest stays on the file.
    assert pinned == list(layers)[1:4] and streamer.streamed == 5
    assert [layer.weight.data_ptr() for layer in layers] == before
    streamer.remove()


def test_pinned_layers_keep_the_same_floor(monkeypatch):
    from core.inference import diffusion_memory, diffusion_offload_prefetch

    layers = torch.nn.ModuleList([torch.nn.Linear(64, 64) for _ in range(6)])
    size = h3i._module_host_bytes(layers[0])
    monkeypatch.setattr(h3i, "_host_available_gb", lambda: cards.HOST_FLOOR_GB + 2.5 * size / 1e9)
    monkeypatch.setattr(h3i, "te_partial_pin_enabled", lambda: True)
    monkeypatch.setattr(h3i, "partial_pin_count", lambda sizes, budget: len(sizes))
    monkeypatch.setattr(diffusion_memory, "_pin_budget_mib", lambda: 10**6)
    asked = []
    monkeypatch.setattr(
        diffusion_offload_prefetch,
        "stream_module_list",
        lambda _o, part, *a, **k: asked.append(len(part)),
    )
    pipe = types.SimpleNamespace(_unsloth_h3_streamers = [])
    cards.stream_encoder_layers(pipe, layers, layers, "cpu", 1, None).remove()
    assert asked == [3]  # the one on the card and two pinned: the budget alone would pin all five


def test_more_streamed_dit_blocks_take_the_encoder_copies_first(release, monkeypatch):
    pipe, built = _load(release, monkeypatch, card = True)
    _latents(pipe, "a red bicycle")
    assert pipe._unsloth_h3_te_kept is built[0]
    assert h3i.demote_dit_blocks(pipe, 0, "a larger canvas")
    assert pipe._unsloth_h3_te_kept is None and pipe._unsloth_h3_plan.te_card is not None
    _latents(pipe, "two cats")
    assert len(built) == 2 and pipe._unsloth_h3_te_kept is built[1]
    pipe.release()


def _wait_for(check):
    import time
    for _ in range(500):
        if check():
            return True
        time.sleep(0.01)
    return False


def test_the_file_is_read_a_few_layers_ahead(monkeypatch):
    layers = [torch.nn.Linear(8, 8, bias = False) for _ in range(8)]
    asked = []
    monkeypatch.setattr(cards, "_willneed", lambda: lambda start, size: asked.append(start))
    monkeypatch.setattr(sys, "platform", "linux")
    first = [layer.weight.data_ptr() for layer in layers]
    ahead = cards.ReadAhead(layers)
    assert _wait_for(lambda: len(asked) == 3) and asked == first[:3]
    ahead.at(2)
    assert _wait_for(lambda: len(asked) == 5) and asked == first[:5]
    ahead.close()
    ahead.at(7)
    assert asked == first[:5]
    assert not [t for t in threading.enumerate() if t.name == "h3-encoder-read-ahead"]


def _held_copies(monkeypatch):
    began, go = threading.Event(), threading.Event()
    real = cards.stream_encoder_layers

    def held(*a, **k):
        began.set()
        while not go.wait(0.01):
            h3i._check_te_stop()
        return real(*a, **k)

    monkeypatch.setattr(cards, "stream_encoder_layers", held)
    return began, go


def test_the_first_image_does_not_wait_for_the_host_copies(release, monkeypatch):
    pipe, built = _load(release, monkeypatch, card = True, layers = 1)
    began, go = _held_copies(monkeypatch)
    want = _latents(pipe, "a red bicycle")
    assert began.wait(60) and pipe._unsloth_h3_te_fill._thread.is_alive()
    cancel = threading.Event()
    cancel.set()
    with h3i.deferred_te_stop_scope(cancel):
        with pytest.raises(RuntimeError):
            pipe._enter("text_encoder")
    assert pipe._unsloth_h3_te_fill._thread.is_alive()
    go.set()
    _latents(pipe, "two cats")
    assert len(built) == 1 and not pipe._unsloth_h3_te_fill._thread.is_alive()
    assert torch.equal(_latents(pipe, "a red bicycle"), want)
    pipe.release()


def test_unload_ends_the_host_copies(release, monkeypatch):
    pipe, built = _load(release, monkeypatch, card = True, layers = 1)
    began, _go = _held_copies(monkeypatch)
    _latents(pipe, "a red bicycle")
    thread = pipe._unsloth_h3_te_fill._thread
    assert began.wait(60) and thread.is_alive()
    pipe.release()
    assert not thread.is_alive() and not pipe._unsloth_h3_streamers
    assert all(p.numel() == 0 for p in built[0].parameters())


def test_stop_of_the_first_image_leaves_nothing_behind(release, monkeypatch):
    pipe, built = _load(release, monkeypatch, card = True, layers = 1)
    began, go = _held_copies(monkeypatch)

    def stop(*_a, **_k):
        raise RuntimeError("stopped")

    gen = torch.Generator("cpu").manual_seed(3)
    args = dict(height = 256, width = 256, generator = gen, output_type = "latent")
    with pytest.raises(RuntimeError, match = "stopped"):
        pipe(prompt = "a red bicycle", callback_on_step_end = stop, **args)
    fill = pipe._unsloth_h3_te_fill
    assert began.wait(60) and fill._thread.is_alive()
    go.set()
    _latents(pipe, "two cats")
    assert len(built) == 1 and pipe._unsloth_h3_te_fill is fill and fill.error is None
    pipe.release()
    assert pipe._unsloth_h3_te_kept is None and pipe._unsloth_h3_te_fill is None
    assert not pipe._unsloth_h3_streamers
    assert all(p.numel() == 0 for p in built[0].parameters())
    assert not [t for t in threading.enumerate() if t.name.startswith("h3-encoder")]


def test_failed_host_copies_read_the_encoder_again(release, monkeypatch):
    pipe, built = _load(release, monkeypatch, card = True, layers = 1)
    with monkeypatch.context() as m:
        m.setattr(cards, "stream_encoder_layers", lambda *a, **k: 1 / 0)
        want = _latents(pipe, "a red bicycle")
        pipe._unsloth_h3_te_fill._thread.join()
    _latents(pipe, "two cats")
    assert len(built) == 2
    assert torch.equal(_latents(pipe, "a red bicycle"), want)
    pipe.release()


def test_a_stopped_first_encode_still_streams_from_the_file(release, monkeypatch):
    pipe, built = _load(release, monkeypatch, card = True, layers = 1)
    real = h3i.qwen3vl_hidden_state
    monkeypatch.setattr(h3i, "qwen3vl_hidden_state", lambda *a, **k: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        _latents(pipe, "a red bicycle")
    assert pipe._unsloth_h3_te_fill._thread is None
    monkeypatch.setattr(h3i, "qwen3vl_hidden_state", real)
    _latents(pipe, "a red bicycle")
    assert len(built) == 1
    pipe.release()


def test_a_repeated_prompt_is_not_encoded_again(release, monkeypatch):
    from core.inference import diffusion_prompt_cache as pc

    pipe, _built = _load(release, monkeypatch, card = True)
    monkeypatch.setattr(pc, "budget_bytes", lambda: 1 << 28)
    assert pc.install(pipe, identity = {"load": "h3"})
    real, calls = h3i.qwen3vl_hidden_state, []
    monkeypatch.setattr(
        h3i, "qwen3vl_hidden_state", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    for prompt in ("a red bicycle", "two cats", "a red bicycle"):
        _latents(pipe, prompt)
    assert len(calls) == 2
    pipe.release()


def test_the_read_ahead_hint_accepts_any_range():
    advise = cards._willneed()
    if advise is not None:
        block = torch.zeros(5000)
        advise(block.data_ptr() + 3, 5000)
        assert not block.any()


def test_the_next_load_counts_the_ram_of_the_parked_encoder(release, monkeypatch):
    from core.inference import diffusion_attention
    from core.inference import diffusion_memory as dm
    from core.inference.diffusion import DiffusionBackend

    rel, te = release
    te = copy.deepcopy(te)
    for layer in te.model.language_model.layers:
        layer.register_buffer("_pad", torch.ones(1 << 20, dtype = torch.uint8))
    size = len(te.model.language_model.layers) - 2
    pipe, built = _load((rel, te), monkeypatch, card = True)
    pipe.release()
    real_files = h3i._hub_files
    monkeypatch.setattr(h3i, "_hub_files", lambda _r, p, **kw: real_files(str(rel), p, **kw))
    monkeypatch.setattr(diffusion_attention, "_SDPA_PROBE_CACHE", {})
    monkeypatch.setenv(h3i.ALLOW_ANY_DEVICE_ENV, "1")
    seen = []
    monkeypatch.setattr(
        h3i, "planned_dit_scheme", lambda *_a, **kw: seen.append(kw["reclaimable_host_gb"])
    )

    def budget(backend):
        backend._h3_image_planned_dit_scheme(backend._state.family, None, None)
        return round(seen.pop() * 1e9 / 2**20)

    backend = DiffusionBackend()
    encoding = []
    real_encode = h3i.qwen3vl_hidden_state

    def encode(*a, **kw):
        encoding.append(budget(backend))
        return real_encode(*a, **kw)

    monkeypatch.setattr(h3i, "qwen3vl_hidden_state", encode)
    try:
        backend.load_pipeline(
            "MiniMaxAI/MiniMax-H3-Image", model_kind = "pipeline", local_files_only = True
        )
        empty = budget(backend)
        for prompt in ("a red bicycle", "two cats"):
            render = dict(width = 256, height = 256, steps = 2, guidance = 1.0, seed = 3)
            assert backend.generate(prompt = prompt, **render)["images"]
        pipe = backend._state.pipe
        assert pipe._unsloth_h3_te_fill.wait() and pipe.text_encoder is None
        kept = pipe._unsloth_h3_te_kept
        streamed = kept.model.language_model.layers[2:]
        own = dm._module_host_mib_on_cpu(streamed)
        assert own >= size and budget(backend) == empty + own
        assert encoding == [empty, empty + own]
    finally:
        backend.unload()
    assert dm._module_host_mib_on_cpu(kept) == 0


@pytest.mark.parametrize("fit", [0, 3])
def test_encoder_layers_still_on_the_file_are_not_counted_off_linux(monkeypatch, fit):
    from core.inference import diffusion_memory as dm
    from core.inference import video_load_host_ram

    monkeypatch.setattr(video_load_host_ram, "_file_mapped_ranges", lambda: [])
    monkeypatch.setattr(dm, "_idle_pinned_pool_mib", lambda: 0)
    monkeypatch.setattr(dm, "_pin_budget_mib", lambda: 0)
    layers = torch.nn.ModuleList([torch.nn.Linear(512, 512, bias = False) for _ in range(6)])
    room = [cards.HOST_FLOOR_GB + 1.0] * (fit + 1) + [0.0]
    monkeypatch.setattr(
        h3i, "_host_available_gb", lambda: room.pop(0) if len(room) > 1 else room[0]
    )
    pipe = types.SimpleNamespace(
        components = {"text_encoder": layers},
        _unsloth_h3_streamers = [],
        _unsloth_h3_te_fill = object(),
    )
    assert dm.pipeline_host_mib(pipe) == 0
    cards.stream_encoder_layers(pipe, layers, layers, "cpu", 1, None)
    assert dm.pipeline_host_mib(pipe) == fit


def test_the_prompt_leaves_the_second_card_outside_its_scope(monkeypatch):
    inside, moved = [], []

    @contextlib.contextmanager
    def scope(_card):
        inside.append(1)
        yield
        inside.pop()

    monkeypatch.setattr(torch.cuda, "device", scope)
    embeds = types.SimpleNamespace(to = lambda d: moved.append((str(d), len(inside))))
    pipe = types.SimpleNamespace(
        tokenizer = lambda *_a, **_k: {"input_ids": [1]},
        _encoder_card = lambda: torch.device("cuda", 1),
        _device = lambda: CUDA,
        _run_encoder = lambda *_a: embeds,
    )
    h3i.MiniMaxH3ImagePipeline.encode_prompt(pipe, "a red bicycle")
    assert moved == [(str(CUDA), 0)]


def _load_mapped(release, monkeypatch, tmp_path):
    pipe, built = _load(release, monkeypatch, card = True)
    pipe._unsloth_h3_plan.te_mapped = True
    load = h3i.load_h3_image_text_encoder
    original = []

    def mapped(*args, **kwargs):
        encoder, mode = load(*args, **kwargs)
        attn = encoder.model.language_model.layers[2].self_attn
        for name in ("q_proj", "k_proj"):
            weight = getattr(attn, name).weight
            path = str(tmp_path / f"{name}-{len(built)}")
            alias = torch.from_file(path, shared = True, size = weight.numel(), dtype = weight.dtype)
            alias.view_as(weight).copy_(weight.detach())
            weight.data = alias.view_as(weight)
        original.append(attn.q_proj.weight.data_ptr())
        return encoder, mode

    monkeypatch.setattr(h3i, "load_h3_image_text_encoder", mapped)
    return pipe, built, original


linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason = "file mappings use procfs"
)


@linux_only
@pytest.mark.parametrize("keep", [False, True])
def test_mapped_encoder_after_dit_demotion(release, monkeypatch, tmp_path, keep):
    monkeypatch.setenv("UNSLOTH_H3_IMAGE_KEEP_CARD", "1" if keep else "0")
    pipe, built, original = _load_mapped(release, monkeypatch, tmp_path)
    try:
        want = _latents(pipe, "a red bicycle")
        fill = pipe._unsloth_h3_te_fill
        assert fill.wait()
        layers = built[0].model.language_model.layers
        assert layers[2].self_attn.q_proj.weight.data_ptr() != original[0]
        assert h3i.demote_dit_blocks(pipe, 0, "a larger canvas")
        if keep:
            assert pipe._unsloth_h3_te_kept is built[0]
            assert layers[2].self_attn.q_proj.weight.data_ptr() == original[0]
        else:
            assert pipe._unsloth_h3_te_kept is None
        for _ in range(2):
            assert torch.equal(want, _latents(pipe, "a red bicycle"))
            assert pipe._unsloth_h3_te_fill.wait()
        assert len(built) == (1 if keep else 2)
        if keep:
            assert fill.release_host_copies()
            assert layers[2].self_attn.q_proj.weight.data_ptr() == original[0]
            assert torch.equal(want, _latents(pipe, "a red bicycle"))
            assert fill.wait() and fill._file_slots
    finally:
        pipe.release()
    assert not fill._file_slots


@linux_only
@pytest.mark.parametrize("fails", ["slot", "stream", "error", "running"])
def test_an_encoder_that_cannot_give_up_its_copies_is_read_again(
    release, monkeypatch, tmp_path, fails
):
    pipe, built, original = _load_mapped(release, monkeypatch, tmp_path)
    try:
        want = _latents(pipe, "a red bicycle")
        fill = pipe._unsloth_h3_te_fill
        assert fill.wait() and len(fill._file_slots) > 2
        if fails == "slot":
            table, _name, host = fill._file_slots[-1]
            fill._file_slots[-1] = (table, "gone", host)
        elif fails == "stream":
            monkeypatch.setattr(fill, "_stream_file", lambda: 1 / 0)
        elif fails == "error":
            fill.error = RuntimeError("no room")
        else:
            monkeypatch.setenv("UNSLOTH_H3_IMAGE_EARLY_EDIT", "0")
            monkeypatch.setattr(fill._thread, "is_alive", lambda: True)
        assert h3i.demote_dit_blocks(pipe, 0, "a larger canvas")
        assert pipe._unsloth_h3_te_kept is None and pipe._unsloth_h3_te_fill is None
        assert not fill._file_slots
        roles = [getattr(s, "_unsloth_role", None) for s in pipe._unsloth_h3_streamers]
        assert "text_encoder" not in roles
        assert all(p.numel() == 0 for p in built[0].parameters())
        assert torch.equal(want, _latents(pipe, "a red bicycle")) and len(built) == 2
    finally:
        pipe.release()


@linux_only
def test_an_edit_during_the_host_copies_keeps_the_second_card(release, monkeypatch, tmp_path):
    import base64
    import io

    from core.inference import diffusion as d
    from core.inference.diffusion_families import detect_family

    # Keep the tiny reference out of the production 4 MP resize and its cache.
    monkeypatch.setenv(h3i.SOURCE_RESIZE_ENV, "0")
    monkeypatch.setattr(h3i, "H3_IMAGE_REFERENCE_SHORT_EDGE", (256, 256))
    monkeypatch.setattr(h3i, "H3_IMAGE_VISION_SHORT_EDGE", (256, 256))
    monkeypatch.setattr(h3i, "_PREPARED_PICTURES", type(h3i._PREPARED_PICTURES)())

    def run(mp, early):
        mp.setenv("UNSLOTH_H3_IMAGE_KEEP_CARD", "1")
        mp.setenv("UNSLOTH_H3_IMAGE_EARLY_EDIT", "1" if early else "0")
        pipe, built, original = _load_mapped(release, mp, tmp_path)
        plan = pipe._unsloth_h3_plan
        plan.layout, plan.slack_gb = "today", 0
        plan.working_gb = h3i.stream_working_gb(plan.layout, 256, 256, 0, plan.vram_gb)
        image_pad = pipe.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        pipe.__dict__["processor"] = types.SimpleNamespace(
            image_processor = types.SimpleNamespace(
                patch_size = 16, temporal_patch_size = 2, merge_size = 2
            ),
            create_mm_token_type_ids = lambda rows: [
                [int(token == image_pad) for token in row] for row in rows
            ],
        )
        backend = d.DiffusionBackend()
        repo = "MiniMaxAI/MiniMax-H3-Image"
        backend._state = d._LoadState(
            pipe, detect_family(repo), repo, repo, "cpu", "float32", False, kind = "pipeline"
        )
        # Hold the first fill at a layer boundary until the edit asks it to finish or close.
        copying = threading.Event()
        completed = []
        stream = cards.stream_encoder_layers

        def record(*args, **kwargs):
            result = stream(*args, **kwargs)
            completed.append(len(result._unsloth_host_copies))
            return result

        mp.setattr(cards, "stream_encoder_layers", record)
        available = h3i._host_available_gb

        def room():
            fill = pipe._unsloth_h3_te_fill
            if (
                fill is not None
                and threading.current_thread() is fill._thread
                and not copying.is_set()
            ):
                layer = built[0].model.language_model.layers[2]
                if layer.self_attn.q_proj.weight.data_ptr() != original[0]:
                    copying.set()
                    for _ in range(3000):
                        if (
                            fill._cancel.wait(0.01)
                            or getattr(fill, "_finish_early", fill._cancel).is_set()
                        ):
                            break
                    else:
                        raise AssertionError("the edit never stopped the fill")
            return available()

        mp.setattr(h3i, "_host_available_gb", room)
        args = dict(width = 256, height = 256, steps = 2, guidance = 1.0, seed = 3)
        try:
            image = backend.generate(prompt = "a red bicycle", **args)["images"][0]
            assert copying.wait(10)
            fill = pipe._unsloth_h3_te_fill
            worker = fill._thread
            assert worker.is_alive() and fill._file_slots
            png = io.BytesIO()
            image.save(png, format = "PNG")
            ref = base64.b64encode(png.getvalue()).decode("ascii")
            edit = backend.generate(prompt = "make it blue", workflow = "edit", init_image = ref, **args)
            assert not worker.is_alive() and plan.dit_resident_blocks == 0
            assert pipe._unsloth_h3_te_fill.wait()
            assert len(built) == (1 if early else 2)
            if early:
                assert pipe._unsloth_h3_te_fill is fill and fill._thread is not worker
                assert pipe._unsloth_h3_te_kept is built[0]
                assert not fill._finish_early.is_set()
                assert len(completed) == 2 and 0 < completed[0] < completed[1]
            third = backend.generate(prompt = "two cats", **args)
            return edit["images"][0].tobytes(), third["images"][0].tobytes()
        finally:
            backend.unload()

    with monkeypatch.context() as mp:
        want = run(mp, False)
    assert run(monkeypatch, True) == want


def test_stop_ends_an_edit_that_waits_for_a_slow_layer(monkeypatch):
    monkeypatch.delenv("UNSLOTH_H3_IMAGE_EARLY_EDIT", raising = False)
    fill = object.__new__(cards.EncoderFill)
    fill.error, fill._file_slots = None, [object()]
    fill._finish_early = threading.Event()
    layer, stop, errors = threading.Event(), threading.Event(), []
    fill._thread = threading.Thread(target = layer.wait, args = (30,), daemon = True)
    fill._thread.start()

    def edit():
        with h3i.deferred_te_stop_scope(stop):
            try:
                fill.release_host_copies()
            except RuntimeError as exc:
                errors.append(exc)

    waiting = threading.Thread(target = edit, daemon = True)
    waiting.start()
    try:
        assert fill._finish_early.wait(5)
        stop.set()
        waiting.join(5)
        assert not waiting.is_alive() and len(errors) == 1
        assert fill._thread.is_alive() and not fill._finish_early.is_set()
        assert len(fill._file_slots) == 1
    finally:
        layer.set()
        fill._thread.join(5)
