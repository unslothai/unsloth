# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Which kernel fast_linear_forward asks for 2 to 4 rows of a 4-bit layer. The kernels are stand-ins, so no card is needed."""

import types

import pytest
import torch

U = pytest.importorskip("unsloth.kernels.utils")

SIZES = ((4096, 4096), (1024, 4096), (14336, 4096), (4096, 14336), (2560, 2560))


@pytest.fixture
def ask(monkeypatch):
    calls = []
    declines = set()

    def kernel(name):
        def call(X, W, state, *args, **kwargs):
            calls.append(name)
            return None if name in declines else torch.zeros(X.shape[0], 1, state.shape[0])

        return call

    monkeypatch.setattr(U, "_USE_NF4_KERNELS", True)
    monkeypatch.setattr(U, "_TRITON_GEMV_EAGER", True)
    monkeypatch.setattr(U, "_GEMV_MAX_ROWS", 4)
    monkeypatch.setattr(U, "_SHIM_ROWS", True)
    monkeypatch.setattr(U, "_nf4_lora_linear", None)
    monkeypatch.setattr(U, "_BNB_GEMM_4BIT", False)
    monkeypatch.setitem(U._DRIVER, "helper", None)
    monkeypatch.setattr(U, "_gemv_rows", kernel("gemv"))
    monkeypatch.setattr(U, "_shim_one_launch", kernel("one"))
    monkeypatch.setattr(U, "fast_gemv", kernel("single"))
    monkeypatch.setattr(U, "_host_matmul_4bit", kernel("unpacked"))

    def forward(
        card,
        rows,
        size = (4096, 4096),
        lora = False,
        declined = (),
    ):
        N, K = size
        monkeypatch.setattr(U, "_SHIM_CARD", {None: card})
        most = 256 if card in U._SHIM_ONE_LAUNCH else 16
        monkeypatch.setattr(U, "shim_most_rows", lambda X: most)
        state = types.SimpleNamespace(shape = (N, K), dtype = torch.bfloat16, quant_type = "nf4")
        A, B = (torch.zeros(4, K), torch.zeros(N, 4)) if lora else (None, None)
        monkeypatch.setattr(
            U,
            "get_lora_parameters_bias",
            lambda proj: (torch.empty(1, dtype = torch.uint8), state, A, B, 1.0, None),
        )
        calls.clear()
        declines.clear()
        declines.update(declined)
        with torch.inference_mode():
            U.fast_linear_forward(torch.nn.Linear(1, 1), torch.zeros(rows, 1, K))
        return list(calls)

    return forward


@pytest.mark.parametrize("lora", [False, True])
def test_rtx_30_takes_the_one_launch_in_every_layer_of_a_chain(ask, lora):
    for rows in (2, 3, 4):
        assert [ask(86, rows, size, lora) for size in SIZES * 3] == [["one"]] * len(SIZES) * 3


# One mark per layer in SIZES, for 2, 3 and 4 rows: x = the one launch.
@pytest.mark.parametrize("card, table", [(75, ".x..x xxxxx xxxxx"), (120, "....x xx.xx xxxxx")])
def test_t4_and_rtx_50_choose_by_layer_size(ask, card, table):
    for rows, marks in zip((2, 3, 4), table.split()):
        asked = [ask(card, rows, size) for size in SIZES]
        assert asked == [["one"] if mark == "x" else ["gemv"] for mark in marks]
        assert asked == [
            ask(card, rows, size) for size in SIZES
        ]  # a recording sees what the plain step saw


@pytest.mark.parametrize("card", [80, 89, 90, 100])
def test_unmeasured_cards_ask_the_rows_gemv_first(ask, card):
    for rows in (2, 3, 4):
        assert all(ask(card, rows, size) == ["gemv"] for size in SIZES)


@pytest.mark.parametrize("card", [75, 80, 86, 89, 90, 100, 120])
def test_one_row_and_five_rows_are_as_before(ask, card):
    for size in SIZES:
        assert ask(card, 1, size) == ["single"]
        assert ask(card, 5, size) == ["one"]


@pytest.mark.parametrize("card", [75, 86, 120])
def test_a_declined_one_launch_goes_on_to_the_rows_gemv(ask, card):
    for rows in (2, 3, 4):
        for size in SIZES:
            assert "unpacked" not in ask(card, rows, size, declined = ("one",))
            assert ask(card, rows, size, declined = ("one", "gemv"))[-1] == "unpacked"


@pytest.mark.parametrize("card", [75, 86, 120])
def test_a_state_kept_as_a_list_asks_the_rows_gemv(ask, card):
    ask(card, 2)  # installs the stand-ins
    state = [None, (64, 64), torch.bfloat16, 64, None, "nf4", None]
    assert not U._one_launch_first(torch.zeros(2, 1, 64), state)


def test_with_bitsandbytes_or_on_radeon_the_card_is_not_asked(ask, monkeypatch):
    monkeypatch.setattr(U, "_SHIM_ROWS", False)  # both leave it off; gfx1200 also reports 12.0
    for card in (75, 86, 120):
        for rows in (2, 3, 4):
            assert all(ask(card, rows, size) == ["gemv"] for size in SIZES)


def test_under_torch_compile_nothing_changes(ask, monkeypatch):
    X = types.SimpleNamespace(is_cuda = True, device = types.SimpleNamespace(index = 0), shape = (2, 1, 64))
    monkeypatch.undo()
    monkeypatch.setattr(U, "_SHIM_ROWS", True)
    monkeypatch.setattr(U, "_is_compiling", lambda: True)
    monkeypatch.setattr(U, "_SHIM_MOST_ROWS", {0: 256})
    monkeypatch.setattr(U, "_SHIM_CARD", {0: 86})
    assert not U._one_launch_first(X, types.SimpleNamespace(shape = (64, 64)))
