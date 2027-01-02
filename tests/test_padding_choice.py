# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The rule must never pick padded where padded measured slower than padding-free."""

import importlib.util
import pathlib
import sys
from types import SimpleNamespace

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "_unsloth_padding_choice", ROOT / "unsloth" / "utils" / "padding_choice.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


pc = _load()

# Qwen3 LoRA (linear FLOPs per token, attention FLOPs per pair), from mfu.py.
Q06 = (3.26e9, 9.18e5)
Q4 = (2.34e10, 2.36e6)
PEAK = {"A100": 312.0, "L4": 121.0, "T4": 65.0}
# Rows: gpu, model, (padded tokens, pairs), measured gain %.
ALP2, ALP8, ALP16 = (472, 6.4e4), (2883, 6.6e5), (6665, 1.6e6)
LONG2, LONG8 = (6176, 9.9e6), (30299, 5.8e7)
MEASURED = [
    ("A100", Q06, ALP2, +15.3), ("A100", Q06, ALP8, +11.0), ("A100", Q06, ALP16, +9.7),
    ("A100", Q06, LONG2, -1.3), ("A100", Q06, LONG8, -28.2),
    ("A100", Q4, ALP2, +16.2), ("A100", Q4, ALP8, +0.7), ("A100", Q4, ALP16, -42.5),
    ("A100", Q4, LONG2, -12.8), ("A100", Q4, LONG8, -33.0),
    ("L4", Q06, ALP2, +17.0), ("L4", Q06, ALP8, -1.3), ("L4", Q06, ALP16, -55.7),
    ("L4", Q06, LONG2, -15.8), ("L4", Q06, LONG8, -34.2),
    ("L4", Q4, ALP2, +3.0), ("L4", Q4, ALP8, -44.4), ("L4", Q4, ALP16, -57.3),
    ("L4", Q4, LONG2, -14.4), ("L4", Q4, LONG8, -32.5),
    ("T4", Q06, ALP2, +31.2), ("T4", Q06, ALP8, -15.8), ("T4", Q06, ALP16, -44.3),
    ("T4", Q06, LONG2, -12.6), ("T4", Q06, LONG8, -31.0),
    ("T4", Q4, ALP2, -20.8), ("T4", Q4, ALP8, -38.4), ("T4", Q4, ALP16, -53.8),
    ("T4", Q4, LONG2, -13.9), ("T4", Q4, LONG8, -32.1),
]  # fmt: skip


@pytest.mark.parametrize("gpu, flops, tokens, gain", MEASURED)
def test_rule_never_picks_padded_where_it_lost(gpu, flops, tokens, gain):
    use_pf, reason, gpu_s = pc.choose_padding(
        flops[0], flops[1], tokens[0], tokens[1], PEAK[gpu], total_microbatches = 10**9
    )
    if gain < 5.0:
        assert use_pf, (gpu, tokens, gain, reason, gpu_s)


def test_rule_picks_padded_in_clear_host_bound_cells():
    wins = [
        (gpu, f, t)
        for gpu, f, t, gain in MEASURED
        if gain >= 14.0 and not (gpu == "L4" and f is Q4)
    ]
    assert wins
    for gpu, f, t in wins:
        use_pf, reason, _ = pc.choose_padding(f[0], f[1], t[0], t[1], PEAK[gpu], 10**9)
        assert not use_pf, (gpu, t, reason)


# sm120 rows: model, (padded tokens, pairs), gain % on torch 2.14.1, gain % on torch 2.10.0.
SM120 = (12, 0)
MEASURED_SM120 = [
    (Q06, ALP2, +5.4, +23.6), (Q06, ALP8, +5.4, +64.5), (Q06, ALP16, -29.2, +59.6),
    (Q06, LONG2, -14.5, -4.9), (Q06, LONG8, -37.0, -16.5),
    (Q4, ALP2, +5.2, +24.1), (Q4, ALP8, -39.6, -19.3), (Q4, ALP16, -53.6, -40.3),
    (Q4, LONG2, -15.2, -12.5), (Q4, LONG8, -35.2, -25.4),
]  # fmt: skip


@pytest.mark.parametrize("flops, tokens, gain_214, gain_210", MEASURED_SM120)
@pytest.mark.parametrize("peak", [500.0, 503.8, 438.9])  # Server, Workstation, Max-Q
def test_sm120_never_picks_padded_where_it_lost(flops, tokens, gain_214, gain_210, peak):
    use_pf, reason, _ = pc.choose_padding(
        flops[0], flops[1], tokens[0], tokens[1], peak, 10**9, capability = SM120
    )
    if min(gain_214, gain_210) < 0:
        assert use_pf, (tokens, gain_214, gain_210, reason)
    if tokens is ALP2:
        assert not use_pf, (tokens, reason)


def test_sm120_with_the_old_threshold_would_pick_a_losing_cell():
    assert pc.choose_padding(*Q06, *ALP16, 500.0, 10**9)[0] is False
    assert pc.choose_padding(*Q06, *ALP16, 500.0, 10**9, capability = SM120)[0] is True


@pytest.mark.parametrize("gpu, cap", [("A100", (8, 0)), ("L4", (8, 9)), ("T4", (7, 5))])
def test_measured_capabilities_keep_their_decisions(gpu, cap):
    for _, flops, tokens, _ in [m for m in MEASURED if m[0] == gpu]:
        args = (flops[0], flops[1], tokens[0], tokens[1], PEAK[gpu], 10**9)
        assert pc.choose_padding(*args)[0] == pc.choose_padding(*args, capability = cap)[0]


@pytest.mark.parametrize("cap", [(9, 0), (10, 0), (10, 3), (8, 6), (12, 1)])
def test_unmeasured_capability_keeps_padding_free(cap):
    # The datasheet peak alone would pick padded here.
    use_pf, reason, _ = pc.choose_padding(*Q06, *ALP2, 989.0, 10**9, capability = cap)
    assert use_pf and "not measured" in reason


def test_short_runs_keep_padding_free():
    use_pf, reason, _ = pc.choose_padding(*Q06, *ALP2, PEAK["A100"], total_microbatches = 240)
    assert use_pf and "too short" in reason
    use_pf, _, _ = pc.choose_padding(*Q06, *ALP2, PEAK["A100"], total_microbatches = 2000)
    assert not use_pf
    # 4 bit compiles far longer, so needs a longer run.
    use_pf, _, _ = pc.choose_padding(
        *Q06, *ALP2, PEAK["A100"], total_microbatches = 2000, load_in_4bit = True
    )
    assert use_pf
    use_pf, _, _ = pc.choose_padding(
        *Q06, *ALP2, PEAK["A100"], total_microbatches = 6000, load_in_4bit = True
    )
    assert not use_pf
    use_pf, _, _ = pc.choose_padding(*Q06, *ALP2, PEAK["A100"], total_microbatches = None)
    assert use_pf


@pytest.mark.parametrize("peak", [None, 0, -1.0])
def test_unknown_gpu_keeps_padding_free(peak):
    assert pc.choose_padding(*Q06, *ALP2, peak, 10**9)[0] is True


def test_effective_max_length_follows_trainer_precedence():
    import dataclasses

    @dataclasses.dataclass
    class Cfg:
        max_length: int = 1024

    model = SimpleNamespace(max_seq_length = 4096)
    # SFTConfig's default is replaced by the model length, as the generated SFTTrainer init does.
    assert pc._effective_max_length(model, Cfg()) == 4096
    assert pc._effective_max_length(model, Cfg(max_length = 512)) == 512
    assert pc._effective_max_length(model, Cfg(max_length = 8192)) == 4096
    assert pc._effective_max_length(SimpleNamespace(), Cfg()) == 1024
    assert pc._effective_max_length(SimpleNamespace(), Cfg(max_length = None)) is None


def test_default_max_length_does_not_clip_long_rows():
    import dataclasses

    @dataclasses.dataclass
    class Cfg:
        max_length: int = 1024

    cap = pc._effective_max_length(SimpleNamespace(max_seq_length = 4096), Cfg())
    _, padded, pairs = pc.estimate_microbatch_tokens([2000, 4000] * 50, 2, cap)
    assert pc.choose_padding(*Q06, padded, pairs, PEAK["A100"], 10**9)[0] is True
    _, padded, pairs = pc.estimate_microbatch_tokens([2000, 4000] * 50, 2, 1024)
    assert pc.choose_padding(*Q06, padded, pairs, PEAK["A100"], 10**9)[0] is False


def test_estimate_microbatch_tokens():
    real, padded, pairs = pc.estimate_microbatch_tokens([100] * 50, 4)
    assert real == padded == 400 and pairs == 4 * 100 * 101 / 2
    real, padded, _ = pc.estimate_microbatch_tokens([10, 1000], 8, max_length = 500)
    assert padded == pytest.approx(
        8 * 500, rel = 0.02
    )  # 8 draws of 2 lengths: max is almost always 500
    assert real < padded
    assert pc.estimate_microbatch_tokens([], 2) is None
    assert pc.estimate_microbatch_tokens([5, 6], 0) is None
    assert pc.estimate_microbatch_tokens(list(range(1, 300)), 3) == pc.estimate_microbatch_tokens(
        list(range(1, 300)), 3
    )


@pytest.mark.parametrize(
    "value, mode",
    [
        (None, "auto"), ("auto", "auto"), ("", "auto"), ("padding_free", "padding_free"),
        ("0", "padding_free"), ("padded", "padded"), ("PADDED", "padded"), ("junk", "auto"),
    ],
)  # fmt: skip
def test_mode(monkeypatch, value, mode):
    if value is None:
        monkeypatch.delenv("UNSLOTH_PADDING_CHOICE", raising = False)
    else:
        monkeypatch.setenv("UNSLOTH_PADDING_CHOICE", value)
    assert pc.padding_choice_mode() == mode


def test_env_overrides_and_failures(monkeypatch):
    monkeypatch.setenv("UNSLOTH_PADDING_CHOICE", "padded")
    assert pc.decide_auto_padding_free(None, None, None, None)[0] is False
    monkeypatch.setenv("UNSLOTH_PADDING_CHOICE", "padding_free")
    assert pc.decide_auto_padding_free(None, None, None, None)[0] is True
    monkeypatch.setenv("UNSLOTH_PADDING_CHOICE", "auto")
    assert pc.decide_auto_padding_free(None, None, None, None)[0] is True
    assert pc.decide_auto_padding_free("org/model", None, None, None)[0] is True

    def boom(*a, **k):
        raise RuntimeError("x")

    monkeypatch.setattr(pc, "_decide", boom)
    use_pf, reason = pc.decide_auto_padding_free(object(), None, None, None)
    assert use_pf is True and "RuntimeError" in reason


class _Tok:
    chat_template = "x"

    def __call__(
        self,
        texts,
        add_special_tokens = False,
    ):
        return {"input_ids": [t.split() for t in texts]}

    def apply_chat_template(
        self,
        messages,
        tokenize = False,
    ):
        return " ".join(m["content"] for m in messages)


def test_row_texts_formats():
    tok = _Tok()
    cfg = SimpleNamespace(dataset_text_field = "text")
    rows = [{"text": "a b c"}, {"text": "d"}]
    assert pc._row_texts(rows, ["text"], cfg, None, tok) == ["a b c", "d"]
    rows = [
        {
            "messages": [
                {"role": "user", "content": "hi there"},
                {"role": "assistant", "content": "yo"},
            ]
        }
    ]
    assert pc._row_texts(rows, ["messages"], cfg, None, tok) == ["hi there yo"]
    rows = [{"prompt": "p q", "completion": " r"}]
    assert pc._row_texts(rows, ["prompt", "completion"], cfg, None, tok) == ["p q r"]
    rows = [{"instruction": "x", "output": "y z"}]
    assert pc._row_texts(rows, ["instruction", "output"], cfg, None, tok) is None
    fmt = lambda row: row["instruction"] + " " + row["output"]
    assert pc._row_texts(rows, ["instruction", "output"], cfg, fmt, tok) == ["x y z"]
    assert pc._row_texts(rows, ["instruction", "output"], cfg, lambda r: [fmt(r)], tok) == ["x y z"]
    assert pc._row_texts(rows, ["instruction", "output"], cfg, lambda r: 3, tok) is None


def test_sample_lengths():
    datasets = pytest.importorskip("datasets")
    tok = _Tok()
    cfg = SimpleNamespace(dataset_text_field = "text")
    ds = datasets.Dataset.from_dict({"text": ["a b c", "d", "e f"]})
    assert sorted(pc._sample_lengths(ds, cfg, tok, None)) == [1, 2, 3]
    ds = datasets.Dataset.from_dict({"input_ids": [[1, 2], [3], [4, 5, 6, 7]]})
    assert sorted(pc._sample_lengths(ds, cfg, None, None)) == [1, 2, 4]
    big = datasets.Dataset.from_dict({"text": ["w " * (i % 7 + 1) for i in range(5000)]})
    lengths = pc._sample_lengths(big, cfg, tok, None)
    assert len(lengths) == pc._SAMPLE_ROWS
    assert pc._sample_lengths(None, cfg, tok, None) is None
    assert pc._sample_lengths(datasets.Dataset.from_dict({"text": []}), cfg, tok, None) is None
    iterable = datasets.Dataset.from_dict({"text": ["a"]}).to_iterable_dataset()
    assert pc._sample_lengths(iterable, cfg, tok, None) is None


def test_total_microbatches():
    cfg = SimpleNamespace(
        per_device_train_batch_size = 2, gradient_accumulation_steps = 4, max_steps = 60
    )
    assert pc._total_microbatches(cfg, 52000) == 240
    cfg = SimpleNamespace(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        max_steps = -1,
        num_train_epochs = 1,
    )
    assert pc._total_microbatches(cfg, 52001) == 26001
    assert pc._total_microbatches(cfg, None) is None


def test_moe_detection():
    assert pc._is_moe(SimpleNamespace(num_experts = 8))
    assert pc._is_moe(SimpleNamespace(n_routed_experts = 64))
    assert not pc._is_moe(SimpleNamespace(num_experts = 0, hidden_size = 8))
    assert not pc._is_moe(SimpleNamespace(hidden_size = 8))


def test_trainer_wires_the_choice():
    src = (ROOT / "unsloth" / "trainer.py").read_text(encoding = "utf-8")
    assert "_auto_padding_choice(" in src
    assert "from unsloth.utils.padding_choice import decide_auto_padding_free" in src


@pytest.mark.parametrize("platform, hip, cuda, available, reason", [
    ("linux", "6.2.41133", None, True, "ROCm"),
    ("win32", None, "13.0", True, "Windows (not measured)"),
    ("win32", "6.2", None, True, "ROCm"),
    ("linux", None, None, False, "not an NVIDIA CUDA device"),
    ("darwin", None, None, False, "not an NVIDIA CUDA device"),
])  # fmt: skip
def test_non_cuda_linux_keeps_padding_free(monkeypatch, platform, hip, cuda, available, reason):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("UNSLOTH_PADDING_CHOICE", "auto")
    monkeypatch.setattr(pc.sys, "platform", platform)
    monkeypatch.setattr(torch.version, "hip", hip, raising = False)
    monkeypatch.setattr(torch.version, "cuda", cuda, raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.backends.cuda, "is_flash_attention_available", lambda: True)
    use_pf, why = pc.decide_auto_padding_free(torch.nn.Linear(2, 2), SimpleNamespace(), None, None)
    assert use_pf is True and reason in why, why


# Alpaca rows, 4-bit LoRA, no flash attention: capability, batch, (real, padded) tokens, ms saved per micro batch by
# padding, seconds saved over 240 cold micro batches. (12, 0): RTX 5090 on Windows; the others on Linux, flash off.
B1, B2, B4, B8 = (180, 181), (369, 507), (750, 1316), (1544, 3252)
WITHOUT_FLASH = [
    ((12, 0), 1, B1, 20.6, -1.7), ((12, 0), 2, B2, 18.1, -0.2), ((12, 0), 2, B2, 36.0, 4.4),
    ((12, 0), 2, B2, 45.9, 5.3), ((12, 0), 2, B2, 57.3, 6.9),
    ((8, 6), 1, B1, 63.3, 5.6), ((8, 6), 2, B2, 80.9, 11.7), ((8, 6), 2, B2, 97.2, 18.5),
    ((8, 6), 2, B2, 65.4, 3.3), ((8, 6), 4, B4, 37.1, -2.3), ((8, 6), 8, B8, -132.8, -59.2),
    ((8, 9), 1, B1, 32.4, -1.6), ((8, 9), 2, B2, 60.0, 9.1), ((8, 9), 2, B2, 46.6, 6.0),
    ((8, 9), 2, B2, 47.7, 1.7), ((8, 9), 4, B4, 37.5, 0.7), ((8, 9), 8, B8, -82.6, -35.0),
]  # fmt: skip


@pytest.mark.parametrize("cap, batch, tokens, ms, saved", WITHOUT_FLASH)
@pytest.mark.parametrize("micro", [60, 240, 500, 10_000])
def test_without_flash_padded_rows_only_where_the_run_ends_sooner(
    cap, batch, tokens, ms, saved, micro
):
    use_pf, why = pc.choose_padding_without_flash(batch, *tokens, micro, cap)
    gain = saved + (micro - 240) * ms / 1000
    assert use_pf or gain > 0.01 * micro * ms / 1000, (why, gain)
    if batch <= 2 and micro == 10_000:
        assert not use_pf, why


@pytest.mark.parametrize("batch, tokens, micro, cap, reason", [
    (1, B1, None, (12, 0), "too short"),
    (1, B1, 10_000, (10, 0), "not measured"),
    (1, B1, 10_000, None, "not measured"),
    (1, (3000, 3000), 10_000, (12, 0), "padding costs"),
    (2, (200, 320), 10_000, (12, 0), "padding costs"),
])  # fmt: skip
def test_without_flash_everything_else_keeps_padding_free(batch, tokens, micro, cap, reason):
    use_pf, why = pc.choose_padding_without_flash(batch, *tokens, micro, cap)
    assert use_pf and reason in why


GB = 2**30


def _card(
    monkeypatch,
    free,
    total = 32,
    allocated = 1,
):
    import torch

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device = None: (free * GB, total * GB))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device = None: allocated * GB)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device = None: allocated * GB)
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda device = None: 1.0)


@pytest.fixture
def windows_choice(monkeypatch):
    """The choice for 8 rows of 200 tokens in batches of 2, on native Windows with an RTX 5090."""
    torch = pytest.importorskip("torch")
    datasets = pytest.importorskip("datasets")
    pc = pytest.importorskip(
        "unsloth.utils.padding_choice"
    )  # in its package, for the memory helpers
    monkeypatch.setenv("UNSLOTH_PADDING_CHOICE", "auto")
    monkeypatch.delenv("WORLD_SIZE", raising = False)
    monkeypatch.setattr(pc.sys, "platform", "win32")
    monkeypatch.setattr(torch.version, "hip", None, raising = False)
    monkeypatch.setattr(torch.version, "cuda", "13.0", raising = False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (12, 0))
    monkeypatch.setattr(torch.backends.cuda, "is_flash_attention_available", lambda: False)
    monkeypatch.setattr(pc, "_block_compile_installed", lambda model: True)
    _card(monkeypatch, free = 30)
    rows = datasets.Dataset.from_list([{"input_ids": [1] * 200}] * 8)

    def padded(steps = 200, trained = 0):
        model = torch.nn.Linear(2, 2).requires_grad_(False)
        if trained:
            model.adapter = torch.nn.Parameter(torch.empty(int(trained * GB) // 4, device = "meta"))
        model.config = SimpleNamespace(hidden_size = 8)
        args = SimpleNamespace(
            per_device_train_batch_size = 2,
            gradient_accumulation_steps = 4,
            max_steps = steps,
            max_length = 1024,
        )
        return not pc.decide_auto_padding_free(model, args, rows, None)[0]

    return padded


@pytest.mark.parametrize(
    "flash, steps, padded", [(False, 200, True), (False, 20, False), (True, 200, False)]
)
def test_windows_asks_for_flash_attention_and_the_length_of_the_run(
    monkeypatch, windows_choice, flash, steps, padded
):
    import torch
    monkeypatch.setattr(torch.backends.cuda, "is_flash_attention_available", lambda: flash)
    assert windows_choice(steps) is padded


def test_windows_keeps_a_model_split_over_gpus_padding_free(monkeypatch, windows_choice):
    monkeypatch.setattr("unsloth.utils.padding_choice._on_several_cards", lambda model: True)
    assert not windows_choice()


@pytest.mark.parametrize(
    "card, trained, padded",
    [
        # Measured on 32 GB; the peak of the whole run stands in for the loaded model.
        (dict(free = 29.4, allocated = 2.4), 0, True),  # Qwen3 0.6B
        (dict(free = 27.9, allocated = 3.9), 0, True),  # Qwen3 1.7B
        (dict(free = 4, allocated = 1), 0, False),
        (dict(free = 12, allocated = 19), 0, False),
        (dict(free = 5.1, total = 8, allocated = 3), 0, True),
        (dict(free = 4.9, total = 8, allocated = 3), 0, False),
        (dict(free = 23, allocated = 8), 0.1, True),
        (
            dict(free = 23, allocated = 8),
            8,
            False,
        ),  # full finetuning: gradients and optimizer come later
    ],
)
def test_windows_pads_only_with_room_on_the_card(
    monkeypatch, windows_choice, card, trained, padded
):
    _card(monkeypatch, **card)
    assert windows_choice(trained = trained) is padded


def test_windows_stays_padding_free_when_free_memory_is_unknown(monkeypatch, windows_choice):
    import torch

    def unreadable(device = None):
        raise RuntimeError("simulated")

    assert windows_choice()
    monkeypatch.setattr(torch.cuda, "mem_get_info", unreadable)
    assert not windows_choice()
