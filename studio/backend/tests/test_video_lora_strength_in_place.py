# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 video: a load that only changes LoRA strengths rewrites them in the resident model and ends bit for bit
where a fresh load would. The GGUF side of it is in test_video_gguf_lora.py."""

from __future__ import annotations

import os
import sys
import threading
import types

import pytest

sys.path.insert(0, os.path.dirname(__file__))

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("diffusers")

from core.inference import video as vid  # noqa: E402
from core.inference import video_lora  # noqa: E402
from test_video_lora_side_branch import D, H3, _community, _net  # noqa: E402

NAMES = ("to_q", "to_k", "to_v")
REQUEST = ("MiniMaxAI/MiniMax-H3", "auto")


def _layers(net):
    return [getattr(net.transformer_blocks[0].attn, n) for n in NAMES]


def _b(net):
    return [layer.lora_B[video_lora.SIDE_BRANCH_ADAPTER].weight for layer in _layers(net)]


def _out(net):
    x = torch.randn(5, D, dtype = torch.bfloat16, generator = torch.Generator().manual_seed(3))
    return [layer(x) for layer in _layers(net)]


def _fresh(files):
    net = _net()
    video_lora.attach_side_branch_(net, files, family = H3)
    return net


def _pipe(
    net,
    files,
    request = REQUEST,
):
    pipe = types.SimpleNamespace(transformer = net)
    specs, baked = _asked(files)
    video_lora.mark_baked(pipe, tuple(e[:3] for e in baked), specs)
    source = video_lora.side_branch_source(request, specs, [e[1] for e in baked])
    setattr(pipe, video_lora.SIDE_BRANCH_SOURCE_ATTR, source)
    return pipe


def _asked(files):
    """What a load gets: every LoRA with its strength, and the ones above 0 resolved."""
    specs = [(f"id{i}", w) for i, (_path, w) in enumerate(files)]
    return specs, tuple((f"l{i}", path, w, None) for i, (path, w) in enumerate(files) if w)


@pytest.fixture
def files(tmp_path):
    one, _ = _community(tmp_path, "one", 1, alpha = 8.0)
    two, _ = _community(tmp_path, "two", 2)
    return one, two


@pytest.mark.parametrize("weights", [(0.35, 0.8), (1.7, 0.8), (1.0, 0.05)])
def test_the_new_strength_equals_a_fresh_load(files, weights):
    net = _fresh([(files[0], 1.0), (files[1], 0.8)])
    where = [p.data_ptr() for p in _b(net)]
    params = _b(net)
    new = list(zip(files, weights))
    assert video_lora.rescale_side_branch_(net, new, family = H3) == 3
    want = _fresh(new)
    assert all(torch.equal(a, b) for a, b in zip(_b(net), _b(want)))
    assert all(torch.equal(a, b) for a, b in zip(_out(net), _out(want)))
    # Same parameters in the same storage: nothing compiled or pinned goes stale.
    assert all(a is b for a, b in zip(_b(net), params))
    assert [p.data_ptr() for p in _b(net)] == where


def test_there_and_back_is_exact(files):
    start = [(files[0], 0.6), (files[1], 1.0)]
    net = _fresh(start)
    before = [p.clone() for p in _b(net)]
    video_lora.rescale_side_branch_(net, [(files[0], 1.9), (files[1], 0.1)], family = H3)
    assert not torch.equal(_b(net)[0], before[0])
    video_lora.rescale_side_branch_(net, start, family = H3)
    assert all(torch.equal(a, b) for a, b in zip(_b(net), before))


def test_the_ram_copy_of_a_streamed_block_changes_too(files, monkeypatch):
    from core.inference import diffusion_memory

    net = _fresh([(files[0], 1.0)])
    q, k, v = _b(net)
    waited = []
    # q sits on the card with a RAM copy, k streams (it reads its RAM copy), v is resident with its copy given back.
    streamed = types.SimpleNamespace(
        cpu_param_dict = {q: q.data.clone(), k: k.data},
        _unsloth_background_pin = types.SimpleNamespace(wait = waited.append),
    )
    resident = types.SimpleNamespace(cpu_param_dict = {})
    monkeypatch.setattr(diffusion_memory, "_offload_groups", lambda module: [streamed, resident])
    video_lora.rescale_side_branch_(net, [(files[0], 0.4)], family = H3)
    want = _b(_fresh([(files[0], 0.4)]))
    assert waited == [streamed]
    assert torch.equal(streamed.cpu_param_dict[q], want[0])
    assert streamed.cpu_param_dict[k].data_ptr() == k.data_ptr()
    assert all(torch.equal(a, b) for a, b in zip((q, k, v), want))


def test_a_ram_copy_made_during_a_render_changes_too(files, monkeypatch):
    from core.inference import diffusion_memory

    net = _fresh([(files[0], 1.0)])
    with torch.inference_mode():
        copies = {p: p.data.clone() for p in _b(net)}
    group = types.SimpleNamespace(cpu_param_dict = copies)
    monkeypatch.setattr(diffusion_memory, "_offload_groups", lambda module: [group])
    video_lora.rescale_side_branch_(net, [(files[0], 0.4)], family = H3)
    want = _b(_fresh([(files[0], 0.4)]))
    assert all(torch.equal(copies[p], w) and torch.equal(p, w) for p, w in zip(_b(net), want))


@pytest.mark.parametrize("policy", ["model", "top"])
def test_a_denoiser_a_stopped_clip_left_on_the_card(files, policy):
    """The offload that follows goes back to the kept host copies, so those need the new strength too."""
    from core.inference import diffusion_memory as dm

    net = _fresh([(files[0], 1.0)])
    if policy == "model":
        hook = types.SimpleNamespace(init_hook = lambda m: m, pre_forward = lambda m, *a, **k: (a, k))
        dm._wrap_cpu_offload_hook(hook, net)
        host = net.__dict__[dm._KEEP_ATTR]["host"]
    else:
        group = types.SimpleNamespace(
            cpu_param_dict = {},
            stream = None,
            onload_device = torch.device("cuda"),
            modules = [net],
            parameters = [],
            buffers = [],
        )
        hook = types.SimpleNamespace(group = group)
        net._diffusers_hook = types.SimpleNamespace(get_hook = lambda name: hook)
        assert dm._skip_top_level_copy_back(net)
        host = getattr(group, dm.TOP_GROUP_HOST_ATTR)
    kept = [v for k, v in host.items() if any(v.data_ptr() == p.data_ptr() for p in _b(net))]
    assert len(kept) == 3
    for p in _b(net):
        p.data = p.data.clone()  # stands in for the copy on the card
    video_lora.rescale_side_branch_(net, [(files[0], 0.4)], family = H3)
    want = _b(_fresh([(files[0], 0.4)]))
    assert all(torch.equal(p, w) for p, w in zip(_b(net), want))
    assert all(any(torch.equal(k, w) for w in want) for k in kept)
    assert not any(k.data_ptr() == p.data_ptr() for k in kept for p in _b(net))


def test_strength_0_is_the_model_without_the_lora_and_comes_back(files):
    start = [(files[0], 0.6), (files[1], 1.0)]
    net = _fresh(start)
    before = [p.clone() for p in _b(net)]
    video_lora.rescale_side_branch_(net, [(files[0], 0.0), (files[1], 0.0)], family = H3)
    assert all(torch.equal(a, b) for a, b in zip(_out(net), _out(_net())))
    video_lora.rescale_side_branch_(net, start, family = H3)
    assert all(torch.equal(a, b) for a, b in zip(_b(net), before))


def test_another_lora_is_refused_before_a_write(files, tmp_path):
    net = _fresh([(files[0], 1.0)])
    before = [p.clone() for p in _b(net)]
    with pytest.raises(ValueError, match = "rank"):
        video_lora.rescale_side_branch_(net, [(files[0], 0.5), (files[1], 0.5)], family = H3)
    assert all(torch.equal(a, b) for a, b in zip(_b(net), before))


def test_only_a_strength_counts_as_a_strength_change(files, monkeypatch):
    held = [(files[0], 1.0), (files[1], 0.8)]
    pipe = _pipe(_fresh(held), held)

    def change(new, request = REQUEST):
        return video_lora.strength_change_files(pipe, request, *_asked(new))

    new = [(files[0], 0.5), (files[1], 0.0)]
    assert change(new) == new
    # An unchanged load is a real reload; so is another setting, LoRA, order or file.
    assert change(held) is None
    assert change(new, ("MiniMaxAI/MiniMax-H3", "low_vram")) is None
    assert change([*new, (files[0], 0.4)]) is None
    specs, baked = _asked([(files[0], 0.5), (files[1], 0.7)])
    assert video_lora.strength_change_files(pipe, REQUEST, specs[::-1], baked[::-1]) is None
    assert video_lora.strength_change_files(pipe, REQUEST, specs, baked[::-1]) is None
    with monkeypatch.context() as m:
        m.setenv(video_lora.STRENGTH_IN_PLACE_ENV, "0")
        assert change(new) is None
        assert not video_lora.strength_in_place(pipe)
    assert video_lora.strength_in_place(pipe)
    os.utime(files[1], ns = (1, 1))
    assert change(new) is None
    # A merged LoRA has no side branch to change.
    merged = types.SimpleNamespace(transformer = _net())
    assert video_lora.strength_change_files(merged, REQUEST, specs, baked) is None
    # A GGUF's branch whose source was not recorded (``record_packed_source``): the page must offer a reload.
    gguf = types.SimpleNamespace(transformer = _fresh(held))
    video_lora.mark_baked(gguf, baked, specs)
    assert video_lora.lora_fuse_status(gguf) == video_lora.LORA_FUSE_SIDE_BRANCH
    assert not video_lora.strength_in_place(gguf)


class _Fam:
    name = H3
    label = "MiniMax-H3"
    modular_workflow = True


@pytest.fixture
def ask(monkeypatch, files):
    """``backend._change_lora_strength`` for a load of ``[(file, strength), ...]``."""
    paths = {f"id{i}": path for i, path in enumerate(files)}
    monkeypatch.setattr(
        video_lora,
        "resolve",
        lambda specs, **_k: tuple((f"l{i[2:]}", paths[i], w, None) for i, w in specs),
    )

    def change(
        backend,
        new,
        token = None,
    ):
        asked = {"loras": _asked(new)[0], "_lora_request": REQUEST}
        return backend._change_lora_strength(_Fam, asked, token)

    return change


def _backend(pipe):
    backend = vid.VideoBackend()
    backend._state = types.SimpleNamespace(
        pipe = pipe, h3_task = None, family = types.SimpleNamespace(name = H3)
    )
    return backend


def test_the_backend_changes_it_after_the_running_clip(files, ask):
    held = [(files[0], 1.0)]
    pipe = _pipe(_fresh(held), held)
    backend = _backend(pipe)
    cancel = threading.Event()
    backend._active_generate_cancel = cancel
    new = [(files[0], 0.3)]
    done = []
    before = [p.clone() for p in _b(pipe.transformer)]
    with backend._generate_lock:
        worker = threading.Thread(target = lambda: done.append(ask(backend, new)))
        worker.start()
        assert cancel.wait(10)
        # The clip still on the card keeps its strength.
        assert all(torch.equal(a, b) for a, b in zip(_b(pipe.transformer), before))
        assert not done
    worker.join(10)
    assert done == [True]
    assert backend._teardown_waiters == 0
    assert all(torch.equal(a, b) for a, b in zip(_b(pipe.transformer), _b(_fresh(new))))
    assert video_lora.baked_lora_specs(pipe) == [{"id": "id0", "weight": 0.3}]


def test_the_status_keeps_a_lora_at_0(files, ask):
    held = [(files[0], 1.0)]
    pipe = _pipe(_fresh(held), held)
    backend = _backend(pipe)
    # Only the build that has the LoRA attached takes a load with nothing above 0.
    assert backend._keeps_loras([{"id": "id0", "weight": 0}])
    assert not backend._keeps_loras([{"id": "other", "weight": 0}])
    assert not vid.VideoBackend()._keeps_loras([{"id": "id0", "weight": 0}])
    # Leaving it out switches it off there; without such a build it is a plain load.
    assert backend._keeps_loras([]) and backend._keeps_loras(None)
    assert not vid.VideoBackend()._keeps_loras([])
    assert ask(backend, [(files[0], 0.0)])
    assert video_lora.baked_lora_specs(pipe) == [{"id": "id0", "weight": 0.0}]
    assert video_lora.lora_fuse_status(pipe) == video_lora.LORA_FUSE_SIDE_BRANCH
    # A clip made now had no LoRA, and the cache writers still see an adapted denoiser.
    assert video_lora.baked_lora_names(pipe) == []
    assert getattr(pipe.transformer, video_lora.LORAS_BAKED_ATTR) is True
    assert ask(backend, held)
    assert video_lora.baked_lora_names(pipe) == ["l0"]
    assert all(torch.equal(a, b) for a, b in zip(_b(pipe.transformer), _b(_fresh(held))))


def test_a_failed_change_loads_the_model(files, ask, monkeypatch):
    held = [(files[0], 1.0)]
    pipe = _pipe(_fresh(held), held)
    backend = _backend(pipe)

    def boom(*_a, **_k):
        raise RuntimeError("no")

    monkeypatch.setattr(video_lora, "rescale_side_branch_", boom)
    assert not ask(backend, [(files[0], 0.3)])
    assert backend._teardown_waiters == 0
    assert video_lora.baked_lora_specs(pipe) == [{"id": "id0", "weight": 1.0}]


def test_a_superseded_load_changes_nothing(files, ask):
    held = [(files[0], 1.0)]
    backend = _backend(_pipe(_fresh(held), held))
    with pytest.raises(RuntimeError, match = "superseded"):
        ask(backend, [(files[0], 0.3)], backend._load_token + 1)
    assert backend._teardown_waiters == 0


def _off(net):
    return [layer.disable_adapters for layer in _layers(net)]


def test_a_lora_left_out_is_a_strength_of_0(files, monkeypatch):
    held = [(files[0], 1.0), (files[1], 0.8)]
    pipe = _pipe(_fresh(held), held)

    def change(picked):
        """``picked``: {position: strength}; the others are not in the request at all."""
        specs = [(f"id{i}", w) for i, w in picked.items()]
        baked = tuple((f"l{i}", files[i], w, None) for i, w in picked.items() if w)
        return video_lora.strength_change_files(pipe, REQUEST, specs, baked)

    assert change({}) == [(files[0], 0.0), (files[1], 0.0)]
    assert change({1: 0.5}) == [(files[0], 0.0), (files[1], 0.5)]
    assert change({0: 0.5}) == [(files[0], 0.5), (files[1], 0.0)]
    assert change({1: 0.5, 0: 0.5}) is None
    # Off already and asked for again: the user wants the model without its LoRA layers.
    video_lora.mark_baked(pipe, (), [])
    assert change({}) is None
    video_lora.mark_baked(pipe, (), _asked(held)[0])
    with monkeypatch.context() as m:
        m.setenv(video_lora.OFF_IN_PLACE_ENV, "0")
        assert change({}) is None and change({1: 0.5}) is None
        assert change({0: 0.0, 1: 0.5}) == [(files[0], 0.0), (files[1], 0.5)]
    # The first one adapts the modulation, so its load took the released denoiser; one without it takes the INT8 one.
    monkeypatch.setattr(
        video_lora,
        "h3_curve_replaced_target",
        lambda paths: "norm_out.linear" if files[0] in list(paths) else None,
    )
    assert change({}) is None and change({1: 0.5}) is None
    assert change({0: 0.5}) == [(files[0], 0.5), (files[1], 0.0)]
    # What the page is told, read once per build.
    assert video_lora.switchable_loras(pipe) == []
    monkeypatch.setattr(video_lora, "h3_curve_replaced_target", lambda paths: None)
    assert video_lora.switchable_loras(pipe) == []
    other = _pipe(_fresh(held), held)
    assert video_lora.switchable_loras(other) == ["id0", "id1"]
    assert video_lora.switchable_loras(None) == []
    monkeypatch.setenv(video_lora.OFF_IN_PLACE_ENV, "0")
    assert video_lora.switchable_loras(other) == []


def test_a_lora_at_0_is_not_computed_and_compiles_once(files, ask):
    held = [(files[0], 1.0)]
    pipe = _pipe(_fresh(held), held)
    backend = _backend(pipe)
    net = pipe.transformer
    graphs = []

    def record(gm, _inputs):
        graphs.append(sum(n.op == "call_function" for n in gm.graph.nodes))
        return gm.forward

    def run(module):
        x = torch.randn(5, D, dtype = torch.bfloat16, generator = torch.Generator().manual_seed(3))
        with torch.no_grad():
            return module(x)

    torch._dynamo.reset()
    try:
        layer = _layers(net)[0]
        compiled = torch.compile(layer, backend = record)
        with_lora = run(compiled)
        plain = _layers(_net())[0]
        for _ in range(2):
            assert ask(backend, [(files[0], 0.0)]) and all(_off(net))
            assert torch.equal(run(compiled), run(plain))
            assert ask(backend, held) and not any(_off(net))
            assert torch.equal(run(compiled), with_lora)
        # One graph with the LoRA and a smaller one without it, each compiled once.
        assert len(graphs) == 2 and graphs[1] < graphs[0]
    finally:
        torch._dynamo.reset()


def test_a_padded_layer_switches_too(files, ask):
    """On NVIDIA cards small INT8 layers sit in a wrapper that hands out the attributes of the layer inside it."""
    from core.inference.diffusion_quant_pad import PadToMinM

    def padded():
        net = _net()
        net.transformer_blocks[0].attn.to_q = PadToMinM(net.transformer_blocks[0].attn.to_q)
        return net

    held = [(files[0], 1.0)]
    net = padded()
    video_lora.attach_side_branch_(net, held, family = H3)
    with_lora = _out(net)
    pipe = _pipe(net, held)
    backend = _backend(pipe)
    assert ask(backend, [(files[0], 0.4)]) and not any(_off(net))
    assert ask(backend, []) and all(_off(net))
    assert all(torch.equal(a, b) for a, b in zip(_out(net), _out(padded())))
    assert ask(backend, held) and not any(_off(net))
    assert all(torch.equal(a, b) for a, b in zip(_out(net), with_lora))


def test_the_reference_model_switches_its_own_denoiser(files, ask):
    held = [(files[0], 1.0)]
    pipe = _pipe(_fresh(held), held)
    pipe.transformer_ref, pipe.transformer = pipe.transformer, None
    backend = _backend(pipe)
    backend._state.h3_task = "ref2va"
    assert ask(backend, [(files[0], 0.0)]) and all(_off(pipe.transformer_ref))
    assert ask(backend, held) and not any(_off(pipe.transformer_ref))


def test_captured_graphs_are_dropped_when_the_lora_goes_or_comes(files, ask):
    held = [(files[0], 1.0)]
    pipe = _pipe(_fresh(held), held)
    resets = []
    pipe._unsloth_cuda_graphs = (types.SimpleNamespace(reset = lambda: resets.append(1)),)
    backend = _backend(pipe)
    for strength, dropped in ((0.5, 0), (0.0, 1), (0.7, 2)):
        assert ask(backend, [(files[0], strength)])
        assert len(resets) == dropped


def test_a_load_from_the_start(files, ask, monkeypatch):
    """``begin_load`` and its worker, with the resident build they ask for again."""
    backend = vid.VideoBackend()
    planned = []
    asked = {}

    def plan(self, *_a, **_k):
        planned.append(True)
        raise RuntimeError("a full load")

    cards = iter(range(99))
    run = backend._run_load

    def worker(**kwargs):
        asked.update(kwargs)
        run(**kwargs)

    # Refuses this model on a Mac.
    monkeypatch.setattr(
        backend, "validate_load_request", lambda *a, **k: vid.detect_video_family(H3)
    )
    monkeypatch.setattr(vid, "refuse_without_guardrail_access", lambda *a, **k: None)
    monkeypatch.setattr(vid, "assert_video_precision_available", lambda *a, **k: None)
    monkeypatch.setattr(vid, "_assert_pick_is_not_speech", lambda *a, **k: None)
    # The automatic card moves with the free memory, and a LoRA on the modulation pins an unset precision.
    monkeypatch.setattr(vid, "auto_cuda_ordinal_for_load", lambda: next(cards))
    monkeypatch.setattr(video_lora, "planned_side_branch_quant", lambda *a, **k: "none")
    monkeypatch.setattr(vid.VideoBackend, "_te_prequant_sources", plan)
    monkeypatch.setattr(backend, "_run_load", worker)
    monkeypatch.setattr(
        vid,
        "account_thread",
        lambda target, kwargs, daemon: types.SimpleNamespace(start = lambda: target(**kwargs)),
    )
    monkeypatch.setattr(backend, "status", lambda: {})

    def in_place(new, **more):
        planned.clear()
        backend._loading = None
        loras = [{"id": i, "weight": w} for i, w in _asked(new)[0]]
        backend.begin_load("MiniMaxAI/MiniMax-H3", model_kind = "pipeline", loras = loras, **more)
        assert (backend._loading is None) != bool(planned)
        return not planned

    held = [(files[0], 1.0)]
    assert not in_place(held)
    pipe = _pipe(_fresh(held), held, request = asked["_lora_request"])
    backend._state = _backend(pipe)._state
    for strength in (0.3, 0.0, 0.7):
        assert in_place([(files[0], strength)])
        got = _b(pipe.transformer)
        if strength:
            assert all(torch.equal(a, b) for a, b in zip(got, _b(_fresh([(files[0], strength)]))))
        else:
            assert not any(b.any() for b in got)
    assert not in_place([(files[0], 0.2)], memory_mode = "low_vram")
    assert not in_place([(files[0], 0.7)])
    assert video_lora.baked_lora_specs(pipe) == [{"id": "id0", "weight": 0.7}]
    # Taken out of the picker: no load, no LoRA layer computed, and the page sees a model without one.
    for back in (0.7, 0.2):
        assert in_place([])
        assert all(_off(pipe.transformer))
        assert video_lora.baked_lora_specs(pipe) == [] and video_lora.baked_lora_names(pipe) == []
        assert all(torch.equal(a, b) for a, b in zip(_out(pipe.transformer), _out(_net())))
        assert in_place([(files[0], back)])
        assert not any(_off(pipe.transformer))
        assert all(
            torch.equal(a, b)
            for a, b in zip(_out(pipe.transformer), _out(_fresh([(files[0], back)])))
        )
    # Asked for once more without it, or with other settings: a real load.
    assert in_place([])
    assert not in_place([])
    assert in_place([(files[0], 0.7)])
    assert not in_place([], memory_mode = "low_vram")
