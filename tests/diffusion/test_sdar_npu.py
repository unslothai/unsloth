# SPDX-License-Identifier: AGPL-3.0-only
"""SDAR sessions leave sampling, cancellation and unsupported inputs with Core."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from unsloth.models import diffusion_infer_block as block
from unsloth.models import diffusion_samplers as samplers
from unsloth.models.diffusion_sdar_npu import SDARNPUGraphs


@pytest.mark.parametrize("enabled", [False, True])
def test_runner_only_receives_model_forwards(monkeypatch, enabled):
    # The first four prompt tokens are committed together with the first step.
    # A new request must also start at position zero.
    seen = []

    def step(model, ids, mask, pos, cache, store):
        seen.append((pos[0].tolist(), store))
        logits = torch.zeros(1, ids.size(1), 5)
        logits[..., 1] = 10
        return logits

    def unexpected(*args):
        raise AssertionError("used the wrong SDAR runner")

    monkeypatch.setattr(block, "_sdar_runner", unexpected if enabled else step)
    for _ in range(2):
        tokens = block.cached_block_sample(
            object(),
            torch.tensor([[2, 2, 2, 2]]),
            family = "sdar",
            block_length = 4,
            steps = 4,
            temperature = 0,
            max_new_tokens = 8,
            mask_id = 4,
            eos_ids = [],
            confidence_threshold = 0.85,
            sdar_runner = step if enabled else None,
        )
        assert tokens.tolist() == [[1] * 8]
    assert seen == [(list(range(8)), True), (list(range(4, 12)), True)] * 2


def test_session_declines_cpu_and_closed_requests():
    session = SDARNPUGraphs()
    ids = torch.ones((1, 4), dtype = torch.long)
    with session:
        with pytest.raises(RuntimeError, match = "already active"):
            session.__enter__()
        with session.request(object(), ids, 4, 32) as runner:
            assert runner is None
    with session.request(object(), ids, 4, 32) as runner:
        assert runner is None
    assert session.replays == 0


def test_sdar_session_is_explicit(monkeypatch):
    graphs = SDARNPUGraphs()
    ids = SimpleNamespace(device = SimpleNamespace(type = "npu"))
    model = object()
    seen = []
    step = object()

    def request(base, inputs, size, budget):
        assert base is model and inputs is ids and (size, budget) == (4, 32)
        return nullcontext(step)

    monkeypatch.setattr(graphs, "request", request)
    monkeypatch.setenv("UNSLOTH_DIFFUSION_KV_CACHE", "1")
    monkeypatch.setattr(
        block, "cached_block_sample", lambda *a, **k: seen.append(k.get("sdar_runner"))
    )
    for option in ({}, {"sdar_npu_graphs": graphs}, {"sdar_npu_graphs": object()}):
        samplers._sdar_sample(
            model, None, ids, None, steps = 4, block_length = 4, max_new_tokens = 32, **option
        )
    assert seen == [None, step, None]


@pytest.mark.parametrize(
    "options",
    [{}, {"compile": False}, {"stop_callback": lambda: False}, {"on_frame": lambda frame: None}],
)
def test_generate_text_respects_callbacks_and_eager(monkeypatch, options):
    net = torch.nn.Linear(2, 2)
    tokenizer = SimpleNamespace(decode = lambda *a, **k: "answer")
    session = SDARNPUGraphs()
    monkeypatch.setattr(samplers, "diffusion_profile_name", lambda m: "sdar")
    monkeypatch.setattr(samplers, "unwrap_diffusion_model", lambda m: m)
    monkeypatch.setattr(samplers, "_profile_mask_id", lambda *a: 4)
    monkeypatch.setattr(samplers, "_eos_ids", lambda *a: [])
    monkeypatch.setattr(samplers, "_encode", lambda *a: (torch.tensor([[1]]), None))

    def sample(*args, **kwargs):
        assert kwargs.get("sdar_npu_graphs") is (None if options else session)
        return torch.tensor([[2]])

    monkeypatch.setitem(samplers._SAMPLERS, "sdar", sample)
    assert (
        samplers.generate_text(
            net, tokenizer, prompt = "question", sdar_npu_graphs = session, **options
        )
        == "answer"
    )


@pytest.mark.parametrize(
    "shape,block,budget,allowed",
    [
        ((2, 4), 4, 4, False),
        ((1, 0), 4, 4, False),
        ((1, 4), 8, 4, False),
        ((1, 4), 4, 0, False),
        ((1, 4), 4, 253, False),
        ((1, 4), 4, 252, True),
        ((1, 3), 4, 8, True),
    ],
)
def test_graph_capacity(shape, block, budget, allowed):
    from unsloth.models.diffusion_sdar_npu import _fits

    ids = torch.zeros(shape, dtype = torch.long)
    assert _fits(ids, block, budget) is allowed
    assert not _fits(ids.float(), block, budget)


def test_kv_cache_opt_out_skips_session(monkeypatch):
    graphs = SDARNPUGraphs()
    monkeypatch.setenv("UNSLOTH_DIFFUSION_KV_CACHE", "0")
    monkeypatch.setattr(samplers, "_block_sample", lambda *a, **k: "eager")
    monkeypatch.setattr(graphs, "request", lambda *a: pytest.fail("disabled cache"))
    ids = SimpleNamespace(device = SimpleNamespace(type = "npu"))
    assert (
        samplers._sdar_sample(
            object(),
            None,
            ids,
            None,
            steps = 4,
            block_length = 4,
            max_new_tokens = 8,
            sdar_npu_graphs = graphs,
        )
        == "eager"
    )


@pytest.mark.gpu
def test_sdar_npu_replay_keeps_previous_output(monkeypatch):
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    if torch.npu.get_device_name(torch.npu.current_device()) != "Ascend910_9362":
        pytest.skip("requires Ascend910_9362")
    from unsloth.models import diffusion_sdar_npu

    monkeypatch.setattr(diffusion_sdar_npu, "_supported", lambda *a: True)

    class Model(torch.nn.Module):
        pass

    base = Model()
    base.scale = torch.nn.Parameter(torch.zeros(1, device = "npu"))
    monkeypatch.setitem(globals(), "apply_rotary_pos_emb", lambda: None)
    ids = torch.arange(4, device = "npu")[None]
    mask = torch.ones((1, 1, 4, 4), device = "npu", dtype = torch.bool)
    with torch.no_grad(), SDARNPUGraphs() as graphs:
        monkeypatch.setattr(graphs, "_forward", lambda x, *a: x + 1)
        with graphs.request(base, ids, 4, 4) as run:
            a = run(base, ids, mask, ids, None, False)
            b = run(base, ids + 10, mask, ids, None, False)
            assert torch.equal(a, ids + 1) and torch.equal(b, ids + 11)
            assert graphs.replays == 2
            with graphs.request(base, ids, 4, 4) as nested:
                assert nested is None
        with torch.inference_mode(), graphs.request(base, ids, 4, 4) as other_mode:
            assert other_mode is None
        with pytest.raises(RuntimeError, match = "Unexpected SDAR"):
            with graphs.request(base, ids, 4, 4) as run:
                run(base, ids, mask, ids, None, True)
        with graphs.request(base, ids, 4, 4) as failed:
            assert failed is None
    assert not graphs._entries
