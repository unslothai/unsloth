# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The prompt enhancer borrows GPU memory from a resident MiniMax-H3-Image model (off by default). No GPU: the image
model's "device" is the CPU, so only the order, the amount, the hand-back and the render lock are covered here."""

from __future__ import annotations

import threading
import types

import pytest

torch = pytest.importorskip("torch")

from core.inference import diffusion_h3_image_lend as lend  # noqa: E402
from core.inference import flux3_prompt_upsampler as pup  # noqa: E402

LAYER = 4 * 256 * 256  # bytes of one member below


def _pipe(encoder_layers = 2, blocks = 3):
    member = lambda: torch.nn.Linear(256, 256, bias = False)
    language = torch.nn.Module()
    language.layers = torch.nn.ModuleList(member() for _ in range(encoder_layers))
    model = torch.nn.Module()
    model.language_model = language
    encoder = torch.nn.Module()
    encoder.model = model
    dit = torch.nn.Module()
    dit.transformer_blocks = torch.nn.ModuleList(member() for _ in range(blocks))
    dit.proj_out = member()
    return types.SimpleNamespace(
        text_encoder = encoder, transformer = dit, _device = lambda: torch.device("cpu")
    )


def _loan(
    pipe,
    free,
    keep = False,
):
    """``free`` grows as members leave: the fake card."""
    state = {"loan": None}

    def free_bytes():
        loan = state["loan"]
        return free + LAYER * len(loan.members if loan is not None else ())

    state["loan"] = lend.Loan(pipe, "cpu", keep_host = keep, free_bytes = free_bytes)
    return state["loan"]


def test_encoder_layers_go_first_and_only_as_many_members_as_needed():
    pipe = _pipe()
    loan = _loan(pipe, 0)
    assert loan.lend(3 * LAYER) >= 3 * LAYER
    assert [label for label, _m in loan.members] == ["te", "te", "dit"]
    assert loan.members[-1][1] is pipe.transformer.transformer_blocks[-1]
    assert [label for label, _m, _b in lend.lendable(pipe, "cpu")] == ["te"] * 2 + ["dit"] * 3 + [
        "dit_rest"
    ]


@pytest.mark.parametrize("keep", [False, True])
def test_weights_and_parameter_identity_survive_two_loans(keep):
    pipe = _pipe()
    params = [p for m in (pipe.text_encoder, pipe.transformer) for p in m.parameters()]
    before = [p.detach().clone() for p in params]
    for _ in range(2):
        loan = _loan(pipe, 0, keep)
        loan.lend(5 * LAYER)
        loan.take_back()
        assert loan.members == []
    after = [p for m in (pipe.text_encoder, pipe.transformer) for p in m.parameters()]
    assert all(a is b for a, b in zip(after, params))
    assert all(torch.equal(a, b) for a, b in zip(after, before))


def test_a_card_with_room_lends_nothing():
    loan = _loan(_pipe(), 9 * LAYER)
    loan.lend(3 * LAYER)
    assert loan.members == []


def test_a_failed_loan_is_handed_back(monkeypatch):
    pipe = _pipe()
    loan = _loan(pipe, 0)
    real, calls = loan._swap, []

    def swap(tensor, source):
        calls.append(tensor)
        if len(calls) == 2:
            raise RuntimeError("out of host memory")
        real(tensor, source)

    monkeypatch.setattr(loan, "_swap", swap)
    with pytest.raises(RuntimeError, match = "host memory"):
        loan.lend(3 * LAYER)
    assert loan.members == []


def test_the_render_lock_is_held_until_the_memory_is_back():
    lock, order = threading.Lock(), []
    lock.acquire()
    borrowed = pup._Borrowed("copy")
    borrowed.slot = lock
    borrowed.loan = types.SimpleNamespace(
        stats = {}, take_back = lambda: order.append(("back", lock.locked()))
    )
    borrowed.close(types.SimpleNamespace(unload = lambda wait: order.append(("stop", lock.locked()))))
    assert order == [("stop", True), ("back", True)]
    assert not lock.locked()


def test_borrowing_is_off_unless_asked(monkeypatch):
    monkeypatch.delenv(pup.ENV_LEND, raising = False)
    assert pup._borrowing("minimax-h3-image") is None
    monkeypatch.setenv(pup.ENV_LEND, "keep")
    assert pup._borrowing("minimax-h3-image").mode == "keep"
    assert pup._borrowing("flux.3-klein") is None
