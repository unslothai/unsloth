# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GRPO shares the prompt between its answers on Ministral 3, Qwen3-VL and Muse Glimmer (text prompts): log-probs and
gradients match every answer run on its own. CPU flex has no backward, so the grad test uses a dense mask."""

import inspect
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_prefix_grouper_qwen3_moe as shared  # noqa: E402  (module loader, streams, dense reference)

pg, pgk, pghf = shared.pg, shared.pgk, shared.pghf
transformers = shared.transformers

TEXT = dict(
    vocab_size = shared.VOCAB,
    hidden_size = 64,
    intermediate_size = 128,
    num_hidden_layers = 2,
    num_attention_heads = 4,
    num_key_value_heads = 2,
    head_dim = 16,
    max_position_embeddings = 128,
    tie_word_embeddings = False,
)


def _ministral3(**text):
    config = transformers.Mistral3Config(
        text_config = dict(
            TEXT,
            model_type = "ministral3",
            rope_parameters = dict(
                rope_type = "yarn",
                rope_theta = 1e6,
                factor = 16.0,
                beta_fast = 32.0,
                beta_slow = 1.0,
                mscale = 1.0,
                mscale_all_dim = 1.0,
                original_max_position_embeddings = 16,  # short, so positions change the query scale
                llama_4_scaling_beta = 0.1,
            ),
            **text,
        ),
        vision_config = dict(
            model_type = "pixtral",
            hidden_size = 32,
            intermediate_size = 64,
            num_hidden_layers = 1,
            num_attention_heads = 2,
            image_size = 28,
            patch_size = 14,
        ),
    )
    return transformers.Mistral3ForConditionalGeneration, config


def _qwen3_vl(**text):
    config = transformers.Qwen3VLConfig(
        text_config = dict(
            TEXT,
            rope_scaling = dict(rope_type = "default", mrope_section = [4, 2, 2], mrope_interleaved = True),
            **text,
        ),
        vision_config = dict(
            depth = 1,
            hidden_size = 32,
            intermediate_size = 64,
            num_heads = 2,
            out_hidden_size = 64,
            deepstack_visual_indexes = [0],
        ),
    )
    return transformers.Qwen3VLForConditionalGeneration, config


def _muse_glimmer(**text):
    text = dict(dict(sliding_window = 64), **text)
    config = transformers.MuseGlimmerConfig(
        text_config = dict(
            TEXT,
            layer_types = ["sliding_attention", "full_attention"],
            layer_rope_theta = [500000.0, 0],
            **text,
        ),
        vision_config = dict(
            hidden_size = 32, intermediate_size = 64, num_hidden_layers = 1, num_attention_heads = 2
        ),
    )
    return transformers.MuseGlimmerForConditionalGeneration, config


FAMILIES = {
    "ministral3": (_ministral3, "Ministral3Config"),
    "qwen3_vl": (_qwen3_vl, "Qwen3VLConfig"),
    "muse_glimmer": (_muse_glimmer, "MuseGlimmerConfig"),
}


@pytest.fixture(autouse = True)
def _eager_kernel(monkeypatch):
    if shared.CUDA:
        yield
        return
    # Same mask and kernel run eager: CPU Inductor builds cost ~20 s.
    monkeypatch.setattr(pgk, "flex_shared_prefix_attention", shared._eager_flex)
    with torch.compiler.set_stance("force_eager"):
        yield


def _ministral3_attention():
    from transformers.models.ministral3 import modeling_ministral3
    return modeling_ministral3.Ministral3Attention


def _model(
    family,
    stream_offset_ok = False,
    **text,
):
    build, needs = FAMILIES[family]
    if not hasattr(transformers, needs):
        pytest.skip(reason = f"transformers {transformers.__version__} has no {needs}")
    if family == "ministral3" and not stream_offset_ok:
        if "cache_position" in inspect.signature(_ministral3_attention().forward).parameters:
            pytest.skip(reason = "this transformers scales Ministral 3 queries by the stream offset")
    cls, config = build(**text)
    torch.manual_seed(0)
    model = (
        cls._from_config(config, attn_implementation = "sdpa").eval().to(shared.DEVICE, shared.DTYPE)
    )
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() > 1:
                torch.nn.init.normal_(p, std = 0.2)
    return model


def _counted(monkeypatch):
    calls, kernel = [], pgk.flex_shared_prefix_attention

    def counted(*args, **kwargs):
        calls.append(1)
        return kernel(*args, **kwargs)

    monkeypatch.setattr(pgk, "flex_shared_prefix_attention", counted)
    return calls


@pytest.mark.parametrize("family", FAMILIES)
def test_shared_prompt_matches_every_answer_alone(family, monkeypatch):
    model = _model(family)
    assert pg.prefix_seg_info_applied(model) is True
    calls = _counted(monkeypatch)
    worst = shared._max_diff(model, shared._groups())
    assert len(calls) == TEXT["num_hidden_layers"]
    assert worst <= shared.TOL, worst


@pytest.mark.parametrize("family", FAMILIES)
def test_an_answer_never_reads_its_neighbour(family):
    model = _model(family)
    assert pg.prefix_seg_info_applied(model) is True
    groups = shared._groups(seed = 5)
    with torch.no_grad():
        before = shared._pg_logps(model, groups)
        prompt, answers = groups[0]
        changed = [(prompt, [(answers[0] + 1) % shared.VOCAB] + answers[1:])] + groups[1:]
        after = shared._pg_logps(model, changed)
    assert float((before[0][0] - after[0][0]).abs().max()) > 1e-3
    for old, new in zip(before[0][1:] + before[1], after[0][1:] + after[1]):
        assert float((old - new).abs().max()) <= shared.TOL


@pytest.mark.parametrize("family", FAMILIES)
def test_gradients_match_every_answer_alone(family, monkeypatch):
    model = _model(family)
    assert pg.prefix_seg_info_applied(model) is True
    groups = shared._groups(seed = 7)
    kernel, calls = shared._dense_reference_kernel(groups)
    monkeypatch.setattr(pgk, "flex_shared_prefix_attention", kernel)
    sum(row.sum() for rows in shared._pg_logps(model, groups) for row in rows).backward()
    assert calls
    got = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none = True)
    sum(shared._row_logps(model, p, c).sum() for p, cs in groups for c in cs).backward()
    want = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    assert set(got) == set(want) and got
    for name, grad in want.items():
        assert float((got[name] - grad).abs().max()) <= 1e-3 * max(
            1.0, float(grad.abs().max())
        ), name


def test_rows_past_the_sliding_window_are_refused_not_leaked():
    model = _model("muse_glimmer", sliding_window = 16)
    assert pg.prefix_seg_info_applied(model) is True
    with torch.no_grad(), pytest.raises(RuntimeError, match = "sliding_window 16"):
        shared._pg_logps(model, shared._groups())


@pytest.mark.parametrize("family", FAMILIES)
def test_dropout_in_the_attention_keeps_it_off(family):
    model = _model(family, attention_dropout = 0.1)
    assert pg.prefix_seg_info_applied(model) is False


@pytest.mark.parametrize("family", FAMILIES)
def test_plain_forward_is_unchanged(family):
    model = _model(family)
    ids = torch.randint(1, shared.VOCAB, (2, 20), device = shared.DEVICE)
    with torch.no_grad():
        before = model(input_ids = ids, use_cache = False).logits
        assert pg.prefix_seg_info_applied(model) is True
        after = model(input_ids = ids, use_cache = False).logits
    assert torch.equal(before, after)


def test_ministral3_scaled_by_the_stream_offset_is_refused(monkeypatch):
    model = _model("ministral3", stream_offset_ok = True)
    attention = _ministral3_attention()
    stock = attention.forward

    def forward(
        self,
        *args,
        cache_position = None,
        **kwargs,
    ):
        return stock(self, *args, **kwargs)

    if "cache_position" not in inspect.signature(stock).parameters:
        monkeypatch.setattr(attention, "forward", forward)
    before = attention.forward
    assert pg.prefix_seg_info_applied(model) is False
    assert attention.forward is before
