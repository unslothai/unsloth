# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Distillation's terminal gap on a vocab-parallel head (2 Gloo ranks, CPU): the head projects only the stop rows,
every rank issues the same scorer calls, and the scores match a float64 dense oracle."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["UNSLOTH_ZOO_DISABLE_GPU_INIT"] = "1"

import sys  # noqa: E402
import types  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_tp_vocab_parallel_logprobs_gloo as vp  # noqa: E402
from test_tp_vocab_parallel_logprobs_gloo import CASES, _build, _head  # noqa: E402
from test_tp_native_oracle import tpn  # noqa: E402

TERMINAL = (7, 11)


def _hidden_forward(model):
    # Unsloth's forward under UNSLOTH_RETURN_HIDDEN_STATES=1: the final hidden states as ``.logits``.
    original = model.forward

    def forward(*args, **kwargs):
        if os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") != "1":
            return original(*args, **kwargs)
        keep = kwargs.pop("logits_to_keep", 0)
        out = tpn._unwrap(model).model(
            input_ids = kwargs["input_ids"], attention_mask = kwargs["attention_mask"]
        )
        h = out.last_hidden_state
        return types.SimpleNamespace(logits = h[:, -keep:] if keep else h)

    model.forward = forward


def _case_gap_rows(rank, world, tmp):
    from torch.distributed.device_mesh import init_device_mesh

    stub = types.ModuleType("unsloth.models.rl_replacements")
    stub._unsloth_pref_logit_transforms = lambda m: (0.0, 0.0, 0.0)
    stub._unsloth_pref_returns_hidden_states = lambda m, t, w: t.shape[-1] == w.shape[1]
    sys.modules["unsloth.models.rl_replacements"] = stub
    import unsloth.models._on_policy_distillation as opd

    ref, model = _build("frozen"), _build("frozen")
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tpn.apply_tensor_parallel(model, mesh["tp"], config = tpn.TPConfig(vocab_parallel_head = True))
    _hidden_forward(model)
    vocab = _head(model).weight.shape[0]
    g = torch.Generator().manual_seed(4)
    B, P, C = 4, 3, 6
    prompt = torch.randint(12, vocab, (B, P), generator = g)
    pmask = torch.ones_like(prompt)
    pmask[1, 0] = 0
    completion = torch.randint(12, vocab, (B, C), generator = g)
    cmask = torch.ones_like(completion)
    completion[0, 3] = 7
    completion[1, 5] = 11
    completion[2, 1] = 7
    cmask[2, 4:] = 0
    completion[2, 5] = 11  # masked stop: not scored
    terminal = torch.tensor(TERMINAL)

    seen = []
    real = opd._hidden_state_logps

    def counting(route, hidden, targets, mask, temperature):
        seen.append(int(targets.numel()))
        return real(route, hidden, targets, mask, temperature)

    opd._hidden_state_logps = counting
    out = {"route": opd._hidden_state_route(model) is not None}
    with torch.no_grad():
        for gap in (True, False):
            for name, comp in (("stops", completion), ("none", completion.clamp(min = 12))):
                seen.clear()
                before = opd.SCORING_ROUTES["hidden_states"]
                out[(gap, name)] = (
                    opd.score_completion_logps(
                        model,
                        prompt,
                        pmask,
                        comp,
                        cmask,
                        temperature = 0.7,
                        terminal_ids = terminal,
                        terminal_gap = gap,
                    ),
                    list(seen),
                    opd.SCORING_ROUTES["hidden_states"] - before,
                )
                # float64 dense oracle on the unsharded copy.
                want = torch.zeros(B, C, dtype = torch.float64)
                for b in range(B):
                    ids = torch.cat([prompt[b][pmask[b].bool()], comp[b]])
                    n = int(pmask[b].sum())
                    h = tpn._unwrap(ref).model(input_ids = ids[None]).last_hidden_state[0]
                    lp = torch.log_softmax((_head(ref)(h).double() / 0.7)[n - 1 : n - 1 + C], -1)
                    for j, t in enumerate(comp[b].tolist()):
                        if not cmask[b, j]:
                            continue
                        merged = torch.logsumexp(lp[j, list(TERMINAL)], 0)
                        if t in TERMINAL:
                            want[b, j] = merged - lp[j, t] if gap else merged
                        elif not gap:
                            want[b, j] = lp[j, t]
                out[(gap, name, "want")] = want
    opd._hidden_state_logps = real
    return out


CASES["gap_rows"] = _case_gap_rows


def _worker(*args):
    # importing this module registers the case in the spawned rank
    vp._worker(*args)


def _spawn(case, world):
    import tempfile

    from tests._rendezvous_port import free_port

    ctx = multiprocessing.get_context("spawn")
    port = free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, case, tmp, {})) for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        assert [p.exitcode for p in procs] == [0] * world
        return [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            for r in range(world)
        ]


def test_terminal_gap_projects_only_stop_rows_on_vocab_parallel_head():
    results = _spawn("gap_rows", 2)
    stops = 3  # completion[2, 5] is masked out
    for rank, res in enumerate(results):
        assert res["route"], "the vocab-parallel hidden-state route was not taken"
        for gap in (True, False):
            for name in ("stops", "none"):
                got, seen, hits = res[(gap, name)]
                assert hits > 0
                torch.testing.assert_close(
                    got.double(), res[(gap, name, "want")], rtol = 1e-4, atol = 1e-4
                )
                if gap and name == "stops":
                    # one call per terminal id plus the targets' own, all on the stop rows only
                    assert seen == [stops] * (len(TERMINAL) + 1), seen
                elif gap:
                    assert seen == [] and torch.all(got == 0), seen
                else:
                    assert seen[0] == 4 * 6, seen
        # the ranks issue the same scorer calls with the same shapes (collectives stay matched)
        for key in res:
            if len(key) == 2:
                assert res[key][1] == results[0][key][1], (rank, key)
