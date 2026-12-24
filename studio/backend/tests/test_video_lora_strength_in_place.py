# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""MiniMax-H3 video: a load that only changes LoRA strengths rewrites them in the resident model and ends bit for bit
where a fresh load would."""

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
    # An unchanged load is a real reload; so is another setting, set, order or file.
    assert change(held) is None
    assert change(new, ("MiniMaxAI/MiniMax-H3", "low_vram")) is None
    assert change(new[:1]) is None
    assert change([]) is None
    specs, baked = _asked([(files[0], 0.5), (files[1], 0.7)])
    assert video_lora.strength_change_files(pipe, REQUEST, specs[::-1], baked[::-1]) is None
    assert video_lora.strength_change_files(pipe, REQUEST, specs, baked[::-1]) is None
    with monkeypatch.context() as m:
        m.setenv(video_lora.STRENGTH_IN_PLACE_ENV, "0")
        assert change(new) is None
    os.utime(files[1], ns = (1, 1))
    assert change(new) is None
    # A merged LoRA has no side branch to change.
    merged = types.SimpleNamespace(transformer = _net())
    assert video_lora.strength_change_files(merged, REQUEST, specs, baked) is None


def _backend(pipe):
    backend = vid.VideoBackend()
    backend._state = types.SimpleNamespace(
        pipe = pipe, h3_task = None, family = types.SimpleNamespace(name = H3)
    )
    return backend


def test_the_backend_changes_it_after_the_running_clip(files):
    held = [(files[0], 1.0)]
    pipe = _pipe(_fresh(held), held)
    backend = _backend(pipe)
    cancel = threading.Event()
    backend._active_generate_cancel = cancel
    new = [(files[0], 0.3)]
    done = []
    before = [p.clone() for p in _b(pipe.transformer)]
    with backend._generate_lock:
        worker = threading.Thread(
            target = lambda: done.append(backend._change_lora_strength(REQUEST, *_asked(new), None))
        )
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


def test_the_status_keeps_a_lora_at_0(files):
    held = [(files[0], 1.0)]
    pipe = _pipe(_fresh(held), held)
    backend = _backend(pipe)
    # Only the build that has the LoRA attached takes a load with nothing above 0.
    assert backend._keeps_loras([{"id": "id0", "weight": 0}])
    assert not backend._keeps_loras([{"id": "other", "weight": 0}])
    assert not backend._keeps_loras([])
    assert not vid.VideoBackend()._keeps_loras([{"id": "id0", "weight": 0}])
    assert backend._change_lora_strength(REQUEST, *_asked([(files[0], 0.0)]), None)
    assert video_lora.baked_lora_specs(pipe) == [{"id": "id0", "weight": 0.0}]
    assert video_lora.lora_fuse_status(pipe) == video_lora.LORA_FUSE_SIDE_BRANCH
    # A clip made now had no LoRA, and the cache writers still see an adapted denoiser.
    assert video_lora.baked_lora_names(pipe) == []
    assert getattr(pipe.transformer, video_lora.LORAS_BAKED_ATTR) is True
    assert backend._change_lora_strength(REQUEST, *_asked(held), None)
    assert video_lora.baked_lora_names(pipe) == ["l0"]
    assert all(torch.equal(a, b) for a, b in zip(_b(pipe.transformer), _b(_fresh(held))))


def test_a_failed_change_loads_the_model(files, monkeypatch):
    held = [(files[0], 1.0)]
    pipe = _pipe(_fresh(held), held)
    backend = _backend(pipe)

    def boom(*_a, **_k):
        raise RuntimeError("no")

    monkeypatch.setattr(video_lora, "rescale_side_branch_", boom)
    assert not backend._change_lora_strength(REQUEST, *_asked([(files[0], 0.3)]), None)
    assert backend._teardown_waiters == 0
    assert video_lora.baked_lora_specs(pipe) == [{"id": "id0", "weight": 1.0}]


def test_a_superseded_load_changes_nothing(files):
    held = [(files[0], 1.0)]
    backend = _backend(_pipe(_fresh(held), held))
    with pytest.raises(RuntimeError, match = "superseded"):
        backend._change_lora_strength(REQUEST, *_asked([(files[0], 0.3)]), backend._load_token + 1)
    assert backend._teardown_waiters == 0


def test_the_load_route_ends_there(files, monkeypatch):
    """``load_pipeline`` itself, with the resident build it asks for again."""
    asked = []
    backend = vid.VideoBackend()
    monkeypatch.setattr(vid, "refuse_without_guardrail_access", lambda *a, **k: None)
    # Refuses this model on a Mac.
    monkeypatch.setattr(
        backend, "validate_load_request", lambda *a, **k: vid.detect_video_family(H3)
    )
    monkeypatch.setattr(
        video_lora, "resolve", lambda specs, **_k: _asked([(files[0], specs[0][1])])[1]
    )
    monkeypatch.setattr(video_lora, "side_branch_transformer_quant", lambda _f, quant, _b: quant)
    monkeypatch.setattr(backend, "status", lambda: {"loaded": True})

    def load(weight, **more):
        return backend.load_pipeline(
            "MiniMaxAI/MiniMax-H3",
            model_kind = "pipeline",
            loras = [{"id": "id0", "weight": weight}],
            **more,
        )

    def first(request, loras, baked, token):
        asked.append(request)
        return True

    with monkeypatch.context() as m:
        m.setattr(backend, "_change_lora_strength", first)
        assert load(1.0) == {"loaded": True}
        load(1.0, memory_mode = "low_vram")
    assert asked[0] != asked[1]

    held = [(files[0], 1.0)]
    pipe = _pipe(_fresh(held), held, request = asked[0])
    backend._state = _backend(pipe)._state
    assert load(0.3) == {"loaded": True}
    # Nothing above 0, then back.
    assert load(0.0) == {"loaded": True}
    assert not _b(pipe.transformer)[0].any()
    assert load(0.3) == {"loaded": True}
    assert backend._state.pipe is pipe
    assert all(
        torch.equal(a, b) for a, b in zip(_b(pipe.transformer), _b(_fresh([(files[0], 0.3)])))
    )
