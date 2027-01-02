# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(__file__))

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("diffusers")
from safetensors.torch import save_file  # noqa: E402

from core.inference import diffusion_memory, rocm_card_room, video_lora  # noqa: E402
from core.inference import video as vid  # noqa: E402
from test_video_lora_side_branch import D, H3, _net  # noqa: E402
from test_video_lora_strength_in_place import (  # noqa: E402
    NAMES,
    REQUEST,
    _b,
    _backend,
    _Fam,
    _fresh,
    _layers,
    _off,
    _out,
)


@pytest.fixture(autouse = True)
def ram(monkeypatch):
    from core.inference import diffusion_small_host

    held = [16_000]
    monkeypatch.setattr(diffusion_small_host, "host_ram_mib", lambda *_a: (32_000, held[0]))
    return held


@pytest.fixture
def lora(tmp_path):
    def make(
        name,
        rank,
        parts = NAMES,
    ):
        gen = torch.Generator().manual_seed(sum(map(ord, name)))
        state = {}
        for part in parts:
            at = f"transformer_blocks.0.attn.{part}"
            state[f"{at}.lora_A.weight"] = torch.randn(rank, D, generator = gen) * 0.1
            state[f"{at}.lora_B.weight"] = torch.randn(48, rank, generator = gen) * 0.1
        path = tmp_path / f"{name}.safetensors"
        save_file(state, str(path))
        return str(path)

    return make


@pytest.fixture
def loaded(monkeypatch):
    monkeypatch.setattr(
        video_lora,
        "resolve",
        lambda specs, **_k: tuple((os.path.basename(i)[:-12], i, w, None) for i, w in specs if w),
    )
    monkeypatch.setattr(video_lora, "refuse_unusable_loras", lambda *a, **k: None)

    def load(files, net = None):
        net = net or _net()
        video_lora.attach_side_branch_(net, files, family = H3)
        pipe = types.SimpleNamespace(transformer = net)
        video_lora.mark_baked(pipe, tuple(e[:3] for e in video_lora.resolve(files)), files)
        source = video_lora.side_branch_source(REQUEST, files, [p for p, _w in files])
        setattr(pipe, video_lora.SIDE_BRANCH_SOURCE_ATTR, source)
        backend = _backend(pipe)
        backend._state.h3_residency = None
        backend._state.denoiser_streamed = True

        def ask(new, request = REQUEST):
            asked = {"loras": list(new), "_lora_request": request}
            return backend._change_lora_strength(_Fam, asked, None)

        return backend, pipe, ask

    return load


def _same(net, files):
    want = _fresh(files)
    for got, new in zip(_layers(net), _layers(want)):
        for part in ("lora_A", "lora_B"):
            a, b = (getattr(x, part)[video_lora.SIDE_BRANCH_ADAPTER] for x in (got, new))
            assert torch.equal(a.weight, b.weight)
            assert (a.in_features, a.out_features) == (b.in_features, b.out_features)
        assert got.scaling == new.scaling and got.r == new.r
    return all(torch.equal(a, b) for a, b in zip(_out(net), _out(want)))


def test_a_model_on_the_second_card_is_changed_there(lora, loaded, monkeypatch):
    """The load thread starts on the first card, and its free memory decided whether a larger LoRA fits."""
    from core.inference import video as v

    backend, _pipe, ask = loaded([(lora("one", 4), 1.0)])
    backend._state.gpu_ordinal = backend._state.placed_ordinal = 1
    on, used = [0], []

    @contextlib.contextmanager
    def card(ordinal):
        before, on[0] = on[0], on[0] if ordinal is None else ordinal
        yield
        on[0] = before

    monkeypatch.setattr(v, "diffusion_device_scope", card)
    monkeypatch.setattr(v, "_h3_lora_fits", lambda *a: used.append(on[0]) or True)
    assert ask([(lora("two", 9), 1.0)])
    assert used and set(used) == {1} and on == [0]


@pytest.mark.parametrize("rank", [2, 4, 9])
def test_another_lora_is_what_a_load_with_it_gives(lora, loaded, rank):
    _backend_, pipe, ask = loaded([(lora("one", 4), 1.0)])
    params = _b(pipe.transformer)
    vars(pipe)[rocm_card_room._DONE_ATTR] = {"renders": 9, "loras": (), "whole": False}
    new = [(lora("two", rank), 0.7)]
    assert ask(new)
    assert vars(pipe)[rocm_card_room._DONE_ATTR]["loras"] is None
    assert _same(pipe.transformer, new)
    assert all(a is b for a, b in zip(_b(pipe.transformer), params))
    assert video_lora.baked_lora_names(pipe) == ["two"]
    assert video_lora.baked_lora_specs(pipe) == [{"id": new[0][0], "weight": 0.7}]
    assert video_lora.switchable_loras(pipe) == [new[0][0]]


def test_a_second_lora_beside_a_fast_one_and_out_again(lora, loaded):
    fast, style, other = lora("fast", 8), lora("style", 2), lora("other", 3)
    _backend_, pipe, ask = loaded([(fast, 1.0)])
    for new in (
        [(fast, 1.0), (style, 0.8)],
        [(fast, 1.0), (other, 0.5)],
        [(other, 0.5), (fast, 1.0)],
        [(style, 1.0)],
        [(fast, 1.0)],
    ):
        assert ask(new)
        assert _same(pipe.transformer, new)
        assert [s["id"] for s in video_lora.baked_lora_specs(pipe)] == [p for p, _w in new]
    assert ask([(fast, 0.3)]) and _same(pipe.transformer, [(fast, 0.3)])
    assert ask([]) and all(_off(pipe.transformer))
    assert all(torch.equal(a, b) for a, b in zip(_out(pipe.transformer), _out(_net())))
    assert ask([(style, 1.0)]) and _same(pipe.transformer, [(style, 1.0)])


def test_a_small_int8_layer_in_its_padding_wrapper(lora, loaded):
    from core.inference.diffusion_quant_pad import PadToMinM

    def padded():
        net = _net()
        net.transformer_blocks[0].attn.to_q = PadToMinM(net.transformer_blocks[0].attn.to_q)
        return net

    _backend_, pipe, ask = loaded([(lora("one", 4), 1.0)], padded())
    for new in ([(lora("two", 7), 1.0)], [(lora("part", 3, ("to_k", "to_v")), 1.0)]):
        assert ask(new)
        fresh = padded()
        video_lora.attach_side_branch_(fresh, new, family = H3)
        assert all(torch.equal(a, b) for a, b in zip(_out(pipe.transformer), _out(fresh)))


def test_layers_that_the_new_lora_leaves_alone_are_skipped(lora, loaded):
    full, part = lora("full", 4), lora("part", 6, ("to_k",))
    _backend_, pipe, ask = loaded([(full, 1.0)])
    net = pipe.transformer
    assert ask([(part, 1.0)])
    assert _off(net) == [True, False, True]
    want = [plain if off else new for off, plain, new in zip(_off(net), _out(_net()), _out(net))]
    fresh = _net()
    video_lora.attach_side_branch_(fresh, [(part, 1.0)], family = H3)
    assert all(torch.equal(a, b) for a, b in zip(_out(net), want))
    assert all(torch.equal(a, b) for a, b in zip(_out(net), _out(fresh)))
    assert [p.shape[1] for p in _b(net)] == [1, 6, 1]
    assert ask([(part, 0.4)]) and _off(net) == [True, False, True]
    assert ask([(full, 1.0)]) and not any(_off(net))
    assert _same(net, [(full, 1.0)])


def test_what_still_loads_the_model(lora, loaded, monkeypatch, ram):
    part, full = lora("part", 4, ("to_k", "to_v")), lora("full", 4)
    backend, pipe, ask = loaded([(part, 1.0)])
    before = [p.clone() for p in pipe.transformer.parameters()]
    assert not ask([(full, 1.0)])
    other = lora("other", 2, ("to_k",))
    assert not ask([(other, 1.0)], request = ("MiniMaxAI/MiniMax-H3", "low_vram"))
    with monkeypatch.context() as m:
        m.setenv("UNSLOTH_VIDEO_LORA_SWAP", "0")
        assert not ask([(other, 1.0)])
    with monkeypatch.context() as m:
        m.setattr(video_lora, "h3_curve_replaced_target", lambda paths: "norm_out.linear")
        assert not ask([(other, 1.0)])
    with monkeypatch.context() as m:
        m.setattr(vid, "_h3_lora_fits", lambda *_a: False)
        assert not ask([(lora("large", 64, ("to_k",)), 1.0)])
        assert all(torch.equal(a, b) for a, b in zip(pipe.transformer.parameters(), before))
        ram[0] = 1_000
        assert not ask([(other, 1.0)])
        ram[0] = 16_000
        assert ask([(other, 1.0)])
    assert backend._teardown_waiters == 0


@pytest.mark.parametrize("at", ["_put", "_refresh_sizes"])
def test_an_error_in_the_middle_leaves_no_half_lora(lora, loaded, monkeypatch, at):
    from core.inference import video_lora_swap

    backend, pipe, ask = loaded([(lora("one", 4), 1.0)])
    real, calls = getattr(video_lora_swap, at), []

    def boom(*args, **kwargs):
        calls.append(1)
        if at != "_put" or len(calls) == 2:
            raise RuntimeError("no")
        real(*args, **kwargs)

    monkeypatch.setattr(video_lora_swap, at, boom)
    new = [(lora("two", 9), 1.0)]
    assert not ask(new)
    assert backend._teardown_waiters == 0
    assert all(_off(pipe.transformer))
    assert all(torch.equal(a, b) for a, b in zip(_out(pipe.transformer), _out(_net())))
    assert video_lora.baked_lora_names(pipe) == [] == video_lora.baked_lora_specs(pipe)
    monkeypatch.setattr(video_lora_swap, at, real)
    assert not ask(new)


def test_stop_before_the_first_write_keeps_the_old_lora(lora, loaded, monkeypatch):
    from core.inference import video_lora_swap

    held = [(lora("one", 4), 1.0)]
    backend, pipe, _ask = loaded(held)
    backend._load_token, real = 7, video_lora_swap._plan

    def stopped_meanwhile(*args):
        backend._load_token += 1
        return real(*args)

    monkeypatch.setattr(video_lora_swap, "_plan", stopped_meanwhile)
    asked = {"loras": [(lora("two", 9), 1.0)], "_lora_request": REQUEST}
    with pytest.raises(vid.VideoLoadStopped):
        backend._change_lora_strength(_Fam, asked, 7)
    assert backend._teardown_waiters == 0
    assert _same(pipe.transformer, held)
    assert video_lora.baked_lora_specs(pipe) == [{"id": held[0][0], "weight": 1.0}]


def test_the_status_during_a_change_names_no_old_lora(lora, loaded, monkeypatch):
    one, two = [(lora("one", 4), 1.0)], [(lora("two", 9), 1.0)]
    _backend_, pipe, ask = loaded(one)
    real, asking = video_lora.h3_curve_replaced_target, []

    def slow(paths):
        if not asking:
            asking.append(1)
            assert ask(two)
        return real(paths)

    monkeypatch.setattr(video_lora, "h3_curve_replaced_target", slow)
    video_lora.switchable_loras(pipe)
    assert video_lora.switchable_loras(pipe) == [two[0][0]]


def test_copies_in_ram_change_with_their_size(lora, loaded, monkeypatch):
    _backend_, pipe, ask = loaded([(lora("one", 4), 1.0)])
    net = pipe.transformer
    q, k, v = _b(net)
    with torch.inference_mode():
        made_in_a_clip = q.data.clone()
    streamed = types.SimpleNamespace(cpu_param_dict = {q: made_in_a_clip, k: k.data})
    resident = types.SimpleNamespace(cpu_param_dict = {})
    whole = {"b": v.data.clone()}
    net.__dict__[diffusion_memory._KEEP_ATTR] = {"host": whole, "owner": {"b": v}}
    monkeypatch.setattr(diffusion_memory, "_offload_groups", lambda module: [streamed, resident])
    for name, rank in (("two", 9), ("three", 9), ("four", 1)):
        new = [(lora(name, rank), 1.0)]
        assert ask(new) and _same(net, new)
        want = _b(_fresh(new))
        copies = [streamed.cpu_param_dict[q], streamed.cpu_param_dict[k], whole["b"]]
        assert all(torch.equal(a, b) for a, b in zip(copies, want))
        assert copies[1].data_ptr() == k.data_ptr()
    assert not any(t.is_inference() for t in (q, k, v, *copies))


def test_the_ram_of_the_old_lora_goes_back_to_the_system(lora, loaded, monkeypatch):
    given_back = []
    monkeypatch.setattr(
        diffusion_memory, "trim_host_heap_after_load", lambda *_a: given_back.append(1)
    )
    _backend_, _pipe, ask = loaded([(lora("one", 4), 1.0)])
    assert not ask([(lora("two", 9), 1.0)], request = ("MiniMaxAI/MiniMax-H3", "low_vram"))
    assert given_back == []
    assert ask([(lora("two", 9), 1.0)]) and given_back == [1]


def test_the_plan_of_a_streamed_model_learns_the_new_sizes(lora, monkeypatch):
    from core.inference import video_lora_swap
    from core.inference import video_minimax_h3_residency as h3

    net = _net()
    video_lora.attach_side_branch_(net, [(lora("one", 4), 1.0)], family = H3)
    group = types.SimpleNamespace(modules = [net.transformer_blocks[0]], parameters = [], buffers = [])
    monkeypatch.setattr(h3, "h3_offload_groups", lambda module: (None, [group]))
    before = h3.group_payload_bytes(group)
    residency = types.SimpleNamespace(top_bytes = 0, block_bytes = [before], host_yield = None)
    more = video_lora_swap._plan(
        net, video_lora._side_branch_deltas(net, [(lora("two", 9), 1.0)], label = "", family = H3), ""
    )[1]
    new = [(lora("two", 9), 1.0)]
    video_lora_swap.prepare(net, new, family = H3, component = "transformer", residency = residency)()
    assert more == 3 * 5 * (D + 48) * 2
    assert residency.block_bytes == [before + more] == [h3.group_payload_bytes(group)]


def test_a_compiled_layer_runs_the_new_lora(lora, loaded):
    one, two = [(lora("one", 4), 1.0)], [(lora("two", 9), 1.0)]
    _backend_, pipe, ask = loaded(one)
    layer = _layers(pipe.transformer)[0]
    graphs = []

    def record(gm, _inputs):
        graphs.append(1)
        return gm.forward

    x = torch.randn(5, D, dtype = torch.bfloat16)
    torch._dynamo.reset()
    try:
        compiled = torch.compile(layer, backend = record)
        for files, count in ((one, 1), (two, 2), (one, 2), ([(lora("three", 9), 1.0)], 2)):
            assert files is one and count == 1 or ask(files)
            with torch.no_grad():
                assert torch.equal(compiled(x), _layers(_fresh(files))[0](x))
            assert len(graphs) == count
    finally:
        torch._dynamo.reset()


def test_the_modulation_layers_of_the_int8_model(tmp_path, monkeypatch):
    from core.inference import video_lora_swap
    from core.inference import video_minimax_h3_adaln as adaln

    basis = torch.randn(adaln.H3_TIME_EMBED_DIM, 9, generator = torch.Generator().manual_seed(1)).t()
    monkeypatch.setattr(adaln, "h3_curve_table", lambda module: torch.zeros(1))
    monkeypatch.setattr(adaln, "h3_time_basis", lambda table, component: basis)

    def net():
        out = _net()
        block = out.transformer_blocks[0]
        block.adaln_proj = torch.nn.Module()
        gen = torch.Generator().manual_seed(2)
        block.adaln_proj.linear = torch.nn.Linear(8, 12, dtype = torch.bfloat16)
        block.adaln_proj.linear.weight.data.normal_(generator = gen)
        block.adaln_proj.linear.bias.data.normal_(generator = gen)
        return out.requires_grad_(False)

    def file(
        name,
        rank,
        modulation = True,
    ):
        at, gen = "transformer_blocks.0.", torch.Generator().manual_seed(rank)
        state = {
            f"{at}attn.to_q.lora_A.weight": torch.randn(rank, D, generator = gen),
            f"{at}attn.to_q.lora_B.weight": torch.randn(48, rank, generator = gen),
        }
        if modulation:
            size = (rank, adaln.H3_TIME_EMBED_DIM)
            state[f"{at}adaln_proj.linear.lora_A.weight"] = torch.randn(*size, generator = gen)
            state[f"{at}adaln_proj.linear.lora_B.weight"] = torch.randn(12, rank, generator = gen)
        save_file(state, str(tmp_path / name))
        return [(str(tmp_path / name), 1.0)]

    def run(module):
        x = torch.randn(3, 8, dtype = torch.bfloat16, generator = torch.Generator().manual_seed(3))
        return module.transformer_blocks[0].adaln_proj.linear(x)

    held = net()
    video_lora.attach_side_branch_(held, file("one", 4), family = H3)
    for files in (file("two", 7), file("three", 3, modulation = False), file("one", 4)):
        video_lora_swap.prepare(held, files, family = H3, component = "transformer")()
        fresh = net()
        video_lora.attach_side_branch_(fresh, files, family = H3)
        assert torch.equal(run(held), run(fresh))
        assert not torch.equal(run(held), run(net())) or "three" in files[0][0]
