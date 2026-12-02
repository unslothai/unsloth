# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Past the recompile limit an LTX-2 block keeps its compiled graphs: a familiar shape hits them, an unseen shape
runs eager, and the run-only mode stays on the render thread (another thread's compile is unaffected)."""

import threading

import pytest

torch = pytest.importorskip("torch")
if not hasattr(getattr(torch, "_dynamo", None), "run"):
    pytest.skip(
        "needs torch._dynamo.run (run-only eval frame); a stubbed torch has none",
        allow_module_level = True,
    )

KEEP_ENV = "UNSLOTH_LTX2_KEEP_GRAPHS_PAST_LIMIT"
LIMIT = 3


def _block_and_counts():
    tl = pytest.importorskip("diffusers.models.transformers.transformer_ltx2")
    from core.inference.diffusion_speed import guard_compiled_blocks
    from core.inference.video_ltx2 import install_stg_compile_adapter

    torch.compiler.reset()
    counts = {"graphs": 0, "compiled_calls": 0}

    def backend(gm, example):
        counts["graphs"] += 1

        def run(*args):
            counts["compiled_calls"] += 1
            return gm.forward(*args)

        return run

    torch.manual_seed(0)
    block = tl.LTX2VideoTransformerBlock(16, 2, 8, 16, 16, 2, 8, 16, perturbed_attn = True).eval()
    root = torch.nn.ModuleList([block])
    block.compile(backend = backend, dynamic = False, fullgraph = True)
    assert guard_compiled_blocks(root) == 1
    assert install_stg_compile_adapter(root) == 1
    return root, block, counts


def _inputs(length):
    g = torch.Generator().manual_seed(length)

    def t(n, w = 16):
        return torch.randn(1, n, w, generator = g)

    return [t(length), t(5), t(3), t(4), t(1, 96), t(1, 96), t(1, 64), t(1, 64), t(1), t(1)]


def _drive(monkeypatch, keep):
    if keep:
        monkeypatch.delenv(KEEP_ENV, raising = False)
    else:
        monkeypatch.setenv(KEEP_ENV, "0")
    root, block, counts = _block_and_counts()
    lengths = [7, 7] + [8 + i for i in range(LIMIT + 1)] + [7]
    log = []
    with (
        torch.inference_mode(),
        torch._dynamo.config.patch(
            {
                k: LIMIT
                for k in ("recompile_limit", "cache_size_limit")
                if hasattr(torch._dynamo.config, k)
            }
        ),
    ):
        for length in lengths:
            x = _inputs(length)
            expected = block.forward(*x, all_perturbed = False)
            before = dict(counts)
            y = block(*x, all_perturbed = torch.tensor(False))
            same = all(torch.allclose(a, b, atol = 1e-5) for a, b in zip(y, expected))
            log.append((length, counts["compiled_calls"] - before["compiled_calls"], same))
    if (root._unsloth_compile_guard.error or "").startswith("RecompileLimitExceeded"):
        pytest.skip(
            "this torch raises the limit as Unsupported: the compile guard drops to eager, as on main"
        )
    return root, block, counts, log


def test_familiar_shape_hits_its_graph_after_the_limit(monkeypatch):
    root, block, counts, log = _drive(monkeypatch, keep = True)
    assert all(same for _, _, same in log)
    assert block._compiled_call_impl is not None  # the DiT kept its compiled path
    assert getattr(root, "_unsloth_compile_guard").error is None
    assert (
        log[-1][0] == 7 and log[-1][1] == 1
    )  # the return to a familiar shape ran its compiled graph
    assert log[-2][1] == 0  # the shape past the limit ran eager
    graphs = counts["graphs"]
    with torch.inference_mode():
        block(*_inputs(99), all_perturbed = False)  # unseen: eager, compiles nothing
    assert counts["graphs"] == graphs
    assert root.__dict__["_unsloth_ltx2_run_only_blocks"] == [1]
    from core.inference.diffusion_bg_compile import force_eager

    calls = counts["compiled_calls"]
    with torch.inference_mode(), force_eager():
        block(
            *_inputs(7), all_perturbed = False
        )  # a background compile in flight: stay off the compiled callable
    assert counts["compiled_calls"] == calls


def test_kill_switch_keeps_the_old_drop_to_eager(monkeypatch):
    root, block, counts, log = _drive(monkeypatch, keep = False)
    assert all(same for _, _, same in log)
    assert block._compiled_call_impl is None
    assert log[-1][1] == 0  # the familiar shape ran eager


def test_run_only_does_not_reach_another_threads_compile(monkeypatch):
    monkeypatch.delenv(KEEP_ENV, raising = False)
    from core.inference.video_ltx2 import _run_only

    other = {"graphs": 0}

    def other_backend(gm, example):
        other["graphs"] += 1
        return gm.forward

    inside = threading.Event()
    release = threading.Event()

    def waits(x):
        inside.set()
        release.wait(10)
        return x + 1

    holder = torch.compile(waits, backend = other_backend, fullgraph = False)
    run_only = _run_only(holder, torch)
    assert run_only is not None
    result = {}

    def render():
        result["out"] = run_only(torch.ones(2))

    t = threading.Thread(target = render)
    t.start()
    assert inside.wait(10)
    # while the render thread sits in run-only mode, another model's first compile still compiles
    fresh = torch.compile(lambda y: y * 3, backend = other_backend)
    assert torch.equal(fresh(torch.ones(2)), torch.full((2,), 3.0))
    release.set()
    t.join(10)
    assert (
        other["graphs"] == 1
    )  # only the other thread's function compiled; the run-only call compiled nothing
    assert torch.equal(result["out"], torch.full((2,), 2.0))
