# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
diffusers = pytest.importorskip("diffusers")

from core.inference import diffusion_prompt_cache as prompt_cache  # noqa: E402

VOCAB = 97


class _Tokenizer:
    """Word-level stand-in for Krea 2's tokenizer: right padding, optional max_length padding and truncation."""

    pad_token_id = 0

    def __call__(
        self,
        text,
        padding = False,
        max_length = None,
        truncation = False,
        return_tensors = None,
    ):
        texts = [text] if isinstance(text, str) else list(text)
        ids = [
            [1 + (sum(map(ord, w)) * 31 + i) % (VOCAB - 1) for i, w in enumerate(t.split())] or [1]
            for t in texts
        ]
        if truncation and max_length:
            ids = [i[:max_length] for i in ids]
        width = max_length if padding == "max_length" else max(len(i) for i in ids)
        mask = [[1] * len(i) + [0] * (width - len(i)) for i in ids]
        ids = [i + [0] * (width - len(i)) for i in ids]
        return transformers.BatchEncoding(
            {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(mask)}
        )


def _qwen3(layers = 4):
    cfg = transformers.Qwen3Config(
        vocab_size = VOCAB,
        hidden_size = 32,
        intermediate_size = 48,
        num_hidden_layers = layers,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
    )
    torch.manual_seed(0)
    return transformers.Qwen3ForCausalLM(cfg).eval()


class _MRoPEAdapter(torch.nn.Module):
    """Accepts Krea 2's 3-axis (3, B, L) mRoPE position_ids on a plain Qwen3 backbone."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    @property
    def dtype(self):
        return next(self.inner.parameters()).dtype

    @property
    def device(self):
        return next(self.inner.parameters()).device

    def forward(
        self,
        input_ids = None,
        attention_mask = None,
        position_ids = None,
        **kwargs,
    ):
        if position_ids is not None and position_ids.ndim == 3:
            position_ids = position_ids[0]
        return self.inner(
            input_ids = input_ids,
            attention_mask = attention_mask,
            position_ids = position_ids,
            **kwargs,
        )


class _Counting:
    def __init__(self, module):
        self.calls = 0
        self.rows = 0

        def hook(_m, _a, kwargs):
            self.calls += 1
            self.rows += int(kwargs["input_ids"].shape[0])

        module.register_forward_pre_hook(hook, with_kwargs = True)


def _krea2():
    from diffusers import Krea2Pipeline

    class Krea2Like(Krea2Pipeline):
        def __init__(self):
            object.__setattr__(self, "text_encoder", _MRoPEAdapter(_qwen3()))
            object.__setattr__(self, "tokenizer", _Tokenizer())
            object.__setattr__(self, "text_encoder_select_layers", (1, 2, 3))
            object.__setattr__(self, "prompt_template_encode_prefix", "<s> ")
            object.__setattr__(self, "prompt_template_encode_suffix", "</s>")
            object.__setattr__(self, "prompt_template_encode_start_idx", 1)
            object.__setattr__(self, "prompt_template_encode_num_suffix_tokens", 1)

    pipe = Krea2Like()

    def run(prompt, **kw):
        return pipe.encode_prompt(
            prompt = prompt,
            device = torch.device("cpu"),
            max_sequence_length = 16,
            **kw,
        )

    return pipe, run


SCENARIOS = {
    "distinct": [["a red fox", "a castle at night", "tea"]],
    "duplicate": [["tea", "a red fox", "tea", "a lighthouse"]],
    "warm_row": ["tea", ["a red fox", "tea", "a lighthouse"]],
    "all_warm": ["tea", "a red fox", ["a red fox", "tea", "tea"]],
    "broadcast": [[""] * 4],
    "same_batch_twice": [["tea", "a red fox", "tea"], ["tea", "a red fox", "tea"]],
    "solo_after_batch": [["tea", "a red fox", "tea"], "tea", "a red fox"],
}

EXPECTED_ROWS = {
    "duplicate": (1, 3),
    "warm_row": (2, 3),
    "all_warm": (2, 2),
    "broadcast": (1, 1),
    "same_batch_twice": (1, 2),
}


def _install(pipe):
    assert prompt_cache.install(pipe, identity = {"family": "t"})
    return prompt_cache.cache_for(pipe)


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for var in (
        "UNSLOTH_DIFFUSION_PROMPT_CACHE",
        "UNSLOTH_DIFFUSION_PROMPT_CACHE_MB",
        "UNSLOTH_DIFFUSION_PROMPT_CACHE_ROWS",
        "UNSLOTH_DIFFUSION_PROMPT_CACHE_PER_TEXT",
    ):
        monkeypatch.delenv(var, raising = False)


def _scenario(steps, rows_on, monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PROMPT_CACHE_ROWS", "1" if rows_on else "0")
    pipe, run = _krea2()
    counter = _Counting(pipe.text_encoder)
    _install(pipe)
    outs = []
    with torch.no_grad():
        for prompts in steps:
            outs.append(run(prompts))
    return (counter.calls, counter.rows), outs


@pytest.mark.parametrize("scenario", sorted(EXPECTED_ROWS))
def test_krea2_encodes_each_distinct_uncached_row_once(scenario, monkeypatch):
    (calls, rows), _ = _scenario(SCENARIOS[scenario], True, monkeypatch)
    assert (calls, rows) == EXPECTED_ROWS[scenario]


@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_krea2_never_exceeds_unsplit_work_and_keeps_layout(scenario, monkeypatch):
    steps = SCENARIOS[scenario]
    (base_calls, base_rows), base = _scenario(steps, False, monkeypatch)
    (head_calls, head_rows), head = _scenario(steps, True, monkeypatch)
    assert head_calls <= base_calls and head_rows <= base_rows
    for b, h in zip(base, head):
        assert h[0].shape == b[0].shape and h[1].shape == b[1].shape
        assert h[1].dtype == torch.bool and torch.equal(h[1], b[1])
        torch.testing.assert_close(h[0], b[0], rtol = 1e-5, atol = 1e-5)


def test_krea2_cfg_broadcast_negative_reuses_warm_solo():
    pipe, run = _krea2()
    counter = _Counting(pipe.text_encoder)
    cache = _install(pipe)
    with torch.no_grad():
        solo = run("")
        batch = run(["", "", "", ""])
    assert counter.calls == 1 and counter.rows == 1
    assert batch[0].shape == (4, *solo[0].shape[1:])
    assert batch[1].shape == (4, *solo[1].shape[1:])
    assert all(torch.equal(batch[0][i], solo[0][0]) for i in range(4))
    assert all(torch.equal(batch[1][i], solo[1][0]) for i in range(4))
    assert cache.stats["hits"] >= 1


def test_krea2_num_images_per_prompt_row_split_matches_plain():
    _, plain = _krea2()
    pipe, run = _krea2()
    counter = _Counting(pipe.text_encoder)
    _install(pipe)
    with torch.no_grad():
        run("tea", num_images_per_prompt = 2)
        got = run(["a red fox", "tea", "a red fox"], num_images_per_prompt = 2)
        want_tea = plain("tea", num_images_per_prompt = 2)
        want_fox = plain("a red fox", num_images_per_prompt = 2)
    assert counter.calls == 2 and counter.rows == 2
    assert got[0].shape[0] == 6 and got[1].shape[0] == 6
    assert torch.equal(got[0][0:2], want_fox[0])
    assert torch.equal(got[0][2:4], want_tea[0])
    assert torch.equal(got[0][4:6], want_fox[0])
    assert torch.equal(got[1][2:4], want_tea[1])


def test_krea2_kill_switch_keeps_the_whole_batch_encode(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DIFFUSION_PROMPT_CACHE_ROWS", "0")
    pipe, run = _krea2()
    counter = _Counting(pipe.text_encoder)
    _install(pipe)
    with torch.no_grad():
        run(["tea", "tea", "tea"])
    assert counter.calls == 1 and counter.rows == 3


def test_krea2_rows_from_solo_entries_equal_the_solo_encode_bit_for_bit():
    pipe, run = _krea2()
    _install(pipe)
    with torch.no_grad():
        tea = run("tea")
        fox = run("a red fox")
        got = run(["a red fox", "tea"])
    assert torch.equal(got[0][0], fox[0][0]) and torch.equal(got[0][1], tea[0][0])
    assert torch.equal(got[1][0], fox[1][0]) and torch.equal(got[1][1], tea[1][0])
