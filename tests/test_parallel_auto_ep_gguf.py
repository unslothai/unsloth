# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""UNSLOTH_PARALLEL=auto on a gguf_packed load of a mixture-of-experts file: sized from the GGUF header, so it can take
DDP or expert parallel instead of the unsized FSDP2 route."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_parallel_auto import _GiB, _ep_env, clean  # noqa: E402, F401  (fixture)

E, I, H = 128, 768, 2048


def _stack(
    name,
    rows,
    cols,
    bits = 4.5,
):
    return (name, (E, rows, cols), int(E * rows * cols * bits / 8), False)


def _tensors(layers = 48, fused = False):
    out = [
        ("token_embd.weight", (151936, H), 175_030_272, False),
        ("output_norm.weight", (H,), 4 * H, True),
        ("output.weight", (151936, H), 255_252_480, False),
    ]
    for i in range(layers):
        p = f"blk.{i}."
        out += [
            (p + "attn_norm.weight", (H,), 4 * H, True),
            (p + "attn_q.weight", (4096, H), 4_718_592, False),
            (p + "ffn_gate_inp.weight", (E, H), 4 * E * H, True),
            _stack(p + "ffn_down_exps.weight", H, I),
        ]
        out += (
            [_stack(p + "ffn_gate_up_exps.weight", 2 * I, H)]
            if fused
            else [_stack(p + f"ffn_{n}_exps.weight", I, H) for n in ("gate", "up")]
        )
    return out


def _auto(
    clean,
    monkeypatch,
    architecture = "qwen35moe",
    tensors = None,
    budget_gib = 24,
):  # noqa: F811
    mp, _, auto = clean
    _ep_env(mp, auto, "Qwen/Qwen3-30B-A3B", budget_gib = budget_gib)
    monkeypatch.setattr(
        auto, "_gguf_moe_header", lambda call: (architecture, tensors or _tensors())
    )
    monkeypatch.setattr(auto, "_fsdp2_keeps_packed", lambda: True)
    return auto


def _load(auto, **kwargs):
    def from_pretrained(
        model_name = None,
        load_in_4bit = True,
        gguf_file = None,
        gguf_packed = False,
        **kwargs,
    ):
        pass

    kwargs = {"gguf_file": "m.gguf", "gguf_packed": True, **kwargs}
    return auto.resolve_for_load(from_pretrained, ("org/moe-GGUF",), kwargs), auto._STATE["reason"]


def test_expert_parallel_when_only_half_the_experts_fit(clean, monkeypatch):  # noqa: F811
    auto = _auto(clean, monkeypatch)
    got, reason = _load(auto)
    assert got == "ep" and os.environ["UNSLOTH_EP_SIZE"] == "2", reason
    assert "64 of the 128 routed experts" in reason, reason


def test_ddp_when_the_file_fits_each_gpu(clean, monkeypatch):  # noqa: F811
    got, reason = _load(_auto(clean, monkeypatch, budget_gib = 80))
    assert got == "ddp" and "UNSLOTH_EP_SIZE" not in os.environ, reason


@pytest.mark.parametrize(
    "case", ["dense", "dequantized", "unknown", "switch", "unreadable", "too_big", "block_swap"]
)
def test_everything_else_keeps_todays_route(clean, monkeypatch, case):  # noqa: F811
    auto = _auto(
        clean,
        monkeypatch,
        architecture = "somemoe" if case == "unknown" else "qwen35moe",
        tensors = [t for t in _tensors() if "_exps" not in t[0]] if case == "dense" else None,
        budget_gib = 8 if case == "too_big" else 24,
    )
    if case == "switch":
        monkeypatch.setenv("UNSLOTH_PARALLEL_AUTO_EP", "0")
    if case == "unreadable":

        def broken(call):
            raise OSError("no header")

        monkeypatch.setattr(auto, "_gguf_moe_header", broken)
    kwargs = {"gguf_packed": False} if case == "dequantized" else {}
    if case == "block_swap":
        kwargs["offload_layers"] = "auto"
    got, reason = _load(auto, **kwargs)
    assert got == ("ddp" if case == "block_swap" else "fsdp2"), reason
    assert "UNSLOTH_EP_SIZE" not in os.environ, reason
    if case == "too_big":
        assert "it is not measured with packed GGUF experts" in reason, reason


def test_ddp_stays_on_a_torch_whose_fsdp2_refuses_packed_blocks(clean, monkeypatch):  # noqa: F811
    auto = _auto(clean, monkeypatch, budget_gib = 8)
    monkeypatch.setattr(auto, "_fsdp2_keeps_packed", lambda: False)
    got, reason = _load(auto)
    assert got == "ddp" and "UNSLOTH_EP_SIZE" not in os.environ, reason


@pytest.mark.parametrize("fused", [False, True])
def test_sizes_follow_the_packed_load(clean, fused):  # noqa: F811
    _, _, auto = clean
    experts, weights, lora, expert_weights, expert_lora = auto._gguf_moe_sizes(
        "qwen35moe", _tensors(layers = 2, fused = fused)
    )
    stacks = 2 * 3 * E * I * H * 4.5 / 8
    assert experts == 128 and expert_weights == pytest.approx(stacks, rel = 1e-6)
    # Embedding and head in 16 bit, the router and norms as stored (float32), the attention linear as packed.
    embeds = 2 * 151936 * H * 2
    rest = embeds + 4 * H + 2 * (4 * H + 4 * E * H + 4_718_592)
    assert weights == pytest.approx(stacks + rest, rel = 1e-6)
    # gate and up are one adapter: E x r x ((I + I) + H), down E x r x (H + I).
    assert expert_lora == 2 * 16 * E * ((2 * I + H) + (H + I))
    assert lora == expert_lora + 2 * 16 * (4096 + H)


def test_the_ngram_table_stays_off_the_gpu(clean):  # noqa: F811
    _, _, auto = clean
    table = ("per_layer_token_embd.weight", (160_000_000, 128), 11_520_000_000, False)
    base = auto._gguf_moe_sizes("qwen4exp", _tensors(2))
    assert auto._gguf_moe_sizes("qwen4exp", [*_tensors(2), table]) == base
    on_gpu = auto._gguf_moe_sizes("qwen4exp", [*_tensors(2), table], tables = False)
    assert on_gpu[1] - base[1] > 10 * _GiB


def test_header_of_a_real_file(clean, tmp_path):  # noqa: F811
    pytest.importorskip("gguf")
    pytest.importorskip("transformers.integrations.gguf.reader")
    from test_gguf_packed_moe_export import _C, _write_qwen35moe_gguf

    _, _, auto = clean
    _write_qwen35moe_gguf(tmp_path / "tiny.gguf")
    architecture, tensors = auto._gguf_moe_header(
        {"model_name": str(tmp_path), "gguf_file": "tiny.gguf"}
    )
    assert architecture == "qwen35moe"
    experts, _, _, _, expert_lora = auto._gguf_moe_sizes(architecture, tensors)
    assert experts == _C["experts"]
    n, h = _C["expert_ffn"], _C["hidden"]
    assert expert_lora == _C["layers"] * 16 * experts * ((2 * n + h) + (h + n))


@pytest.mark.parametrize(
    "gate, up, dense",
    [(2, 2, False), (2, 8, True), (8, 1, True), (30, 30, True)],
    ids = ["same", "two_quants", "one_float", "both_float"],
)
def test_joined_experts_of_two_types_count_dense(clean, monkeypatch, gate, up, dense):  # noqa: F811
    from contextlib import nullcontext
    from types import SimpleNamespace

    from unsloth.models import gguf_packed

    _, _, auto = clean
    ggml = {"gate": gate, "up": up, "down": 2}
    infos = [
        SimpleNamespace(name = f"blk.0.ffn_{k}_exps.weight", shape = (E, I, H), nbytes = 1, ggml_type = v)
        for k, v in ggml.items()
    ]
    header = SimpleNamespace(architecture = "qwen35moe", tensors = infos)
    monkeypatch.setattr(gguf_packed, "_gguf_local_paths", lambda *a: ["m.gguf"])
    monkeypatch.setattr(gguf_packed, "_gguf_reader_types", nullcontext)
    monkeypatch.setattr(gguf_packed, "_merged_header", lambda path: (header, {}))
    _, tensors = auto._gguf_moe_header({"model_name": "org/m", "gguf_file": "m.gguf"})
    assert [t[3] for t in tensors] == [dense, dense, False]


@pytest.mark.parametrize("env", ["UNSLOTH_FORCE_FLOAT32", "UNSLOTH_FORCE_CUSTOM_DTYPE"])
def test_a_forced_dtype_is_not_sized(clean, monkeypatch, env):  # noqa: F811
    monkeypatch.setenv(env, "1")
    got, reason = _load(_auto(clean, monkeypatch))
    assert got == "fsdp2", reason


@pytest.mark.parametrize(
    "bf16, switch, dtype, want",
    [
        (True, "1", None, "ep"),
        (False, "1", None, "fsdp2"),
        (True, "0", None, "fsdp2"),
        (True, "1", "float16", "fsdp2"),
    ],
)
def test_expert_adapters_count_in_the_dtype_they_train_in(
    clean,  # noqa: F811
    monkeypatch,
    bf16,
    switch,
    dtype,
    want,
):
    """float32 expert adapters that would crowd the card train in bfloat16: half the adapters, gradients and state."""
    import torch

    auto = _auto(clean, monkeypatch, budget_gib = 16)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: bf16)
    monkeypatch.setenv("UNSLOTH_AUTO_BF16_LORA", switch)
    monkeypatch.setattr(
        sys.modules["unsloth.models.loader"],
        "_auto_bf16_lora_choice",
        lambda experts, adapters, free, ok, on = True: on and ok and 2 * adapters > 0.25 * free,
        raising = False,
    )
    got, reason = _load(auto, dtype = dtype)
    assert got == want, reason


def _two_cards(monkeypatch, auto, *free):
    """What a rank decides on two 24 GB cards with this much free on each (GiB): every rank sizes, then all share it."""
    entries = []

    class Sized(BaseException):
        pass

    def sized(entry):
        entries.append(entry)
        raise Sized

    for i, gib in enumerate(free):
        monkeypatch.setattr(auto, "_budget", lambda *a, g = gib: (int(g * _GiB), int(23.55 * _GiB)))
        last = i == len(free) - 1
        monkeypatch.setattr(auto, "_gather", (lambda e: [*entries, e]) if last else sized)
        try:
            return _load(auto)
        except Sized:
            pass


# These sizes need 18.97 GiB. The real file, Qwen3-30B-A3B Q4_K_XL, reserved at most 16.5 GiB on a 24 GB card with ep=2
# (up to 0.5 GiB more than with FSDP2), so expert parallel is taken only with 2 GiB to spare.
@pytest.mark.parametrize(
    "free, want",
    [
        ((23.28, 23.28), "ep"),
        ((19.2, 19.2), "ep"),
        ((18.7, 18.7), "fsdp2"),
        ((16.5, 16.5), "fsdp2"),
        ((23.28, 18.7), "fsdp2"),
        ((18.7, 23.28), "fsdp2"),
    ],
)
def test_a_card_with_too_little_free_keeps_todays_choice(clean, monkeypatch, free, want):  # noqa: F811
    auto = _auto(clean, monkeypatch)
    got, reason = _two_cards(monkeypatch, auto, *free)
    assert got == want, reason
    assert ("UNSLOTH_EP_SIZE" in os.environ) is (want == "ep"), reason
    if want == "fsdp2":
        assert os.environ["UNSLOTH_FSDP2"] == "1" and "would still need" in reason, reason
