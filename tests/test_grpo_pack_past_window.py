# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import sys
import types
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers.masking_utils")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_grpo_packed_raw_logits_nograd as harness  # noqa: E402
from test_grpo_packing_leak_probe import (  # noqa: E402, F401
    HELPER,
    _namespace,
    _trainer,
    packing_module,
)

WINDOW = 16
LAYERS = {"layer_types": ["sliding_attention", "full_attention"]}
MODELS = {
    "gemma3": (
        "Gemma3ForCausalLM",
        "Gemma3TextConfig",
        {"head_dim": 8, "query_pre_attn_scalar": 8, **LAYERS},
    ),
    "mistral": ("MistralForCausalLM", "MistralConfig", {}),
    "phi3": ("Phi3ForCausalLM", "Phi3Config", {}),
    "olmo3": ("Olmo3ForCausalLM", "Olmo3Config", LAYERS),
    "cohere2": ("Cohere2ForCausalLM", "Cohere2Config", LAYERS),
    "starcoder2": ("Starcoder2ForCausalLM", "Starcoder2Config", {}),
}
GPT_OSS = (
    "GptOssForCausalLM",
    "GptOssConfig",
    {"head_dim": 8, "num_local_experts": 4, "num_experts_per_tok": 2, **LAYERS},
)


def _tiny(name, impl = "sdpa"):
    model_name, config_name, extra = GPT_OSS if name == "gpt_oss" else MODELS[name]
    module = pytest.importorskip(f"transformers.models.{name}")
    config = getattr(module, config_name)(
        vocab_size = 200,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 256,
        sliding_window = WINDOW,
        pad_token_id = 0,
        bos_token_id = 1,
        eos_token_id = 2,
        **extra,
    )
    config._attn_implementation = impl
    torch.manual_seed(0)
    return getattr(module, model_name)(config).float()


def _logits(model, ids, lengths):
    positions = torch.cat([torch.arange(n) for n in lengths])[None]
    return model(input_ids = ids, position_ids = positions, use_cache = False).logits[0]


def _gradients(model, logits):
    model.zero_grad()
    (logits.log_softmax(-1)[:, 7] * torch.arange(len(logits))).sum().backward()
    return {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}


@pytest.mark.parametrize("name", MODELS)
def test_long_packed_rows_score_like_the_rows_alone(name, packing_module, monkeypatch):
    monkeypatch.setattr(_packing(), "_flash_takes_window", lambda *args: True, raising = False)
    model = _tiny(name).train()
    _namespace()[HELPER](_trainer(), model)
    assert model._unsloth_packed_rows_keep_window == "sdpa"
    assert model.training and not any(m._forward_hooks for m in model.modules())
    ids = torch.randint(3, 200, (1, 73))
    alone = torch.cat(
        [_logits(model, part, [part.shape[1]]) for part in ids.split([25, 40, 8], dim = 1)]
    )
    packed = _logits(model, ids, [25, 40, 8])
    assert torch.allclose(packed, alone, atol = 1e-5)
    expected = _gradients(model, alone)
    for name, grad in _gradients(model, packed).items():
        assert torch.allclose(grad, expected[name], rtol = 1e-3, atol = 1e-4), name


def _packing():
    return sys.modules["unsloth.utils.packing"]


@pytest.mark.parametrize(
    "table, layers, expected",
    [("cpu", "cuda:1", "cuda:1"), ("cuda:0", "cuda:1", "cuda:0"), ("cpu", "cpu", "cpu")],
)
def test_the_check_runs_on_the_gpu_when_the_embedding_is_in_ram(
    table, layers, expected, packing_module
):
    weight, *others = (
        types.SimpleNamespace(device = torch.device(d)) for d in (table, "meta", layers)
    )
    model = types.SimpleNamespace(
        get_input_embeddings = lambda: types.SimpleNamespace(weight = weight),
        parameters = lambda: iter([weight, *others]),
    )
    assert _packing()._input_device(model) == torch.device(expected)


@pytest.mark.parametrize("fault", ["no window", "window too short"])
def test_a_packed_row_with_another_window_is_refused(fault, packing_module, monkeypatch):
    from transformers.models.gemma3 import modeling_gemma3

    window = {"no window": 4096, "window too short": WINDOW - 8}[fault]
    build = modeling_gemma3.create_sliding_window_causal_mask

    def wrong(config, **kwargs):
        config = type(config)(**{**config.to_dict(), "sliding_window": window})
        config._attn_implementation = "sdpa"
        return build(config, **kwargs)

    monkeypatch.setattr(modeling_gemma3, "create_sliding_window_causal_mask", wrong)
    assert _packing().packed_rows_keep_window(_tiny("gemma3")) is False


def test_a_pipeline_is_not_probed(packing_module):
    """The check breaks a forward off after the last layer: over pipeline stages the others would wait in it."""
    from unsloth.models import pp_driver

    model, ran = _tiny("gemma3"), []
    assert _packing().packed_rows_keep_window(model) is True
    model.register_forward_pre_hook(lambda *_: ran.append(1))
    model.__dict__[pp_driver._DRIVER] = object()
    assert _packing().packed_rows_keep_window(model) is False and not ran


def test_every_layer_must_keep_the_window(packing_module, monkeypatch):
    model = _tiny("mistral")
    keeps = _packing().packed_rows_keep_window
    assert keeps(model) is True
    attention = model.model.layers[1].self_attn
    forward = attention.forward

    def without_window(
        *args,
        attention_mask = None,
        position_ids = None,
        **kwargs,
    ):
        starts = (position_ids[0] == 0).nonzero().flatten().tolist() + [position_ids.shape[1]]
        mask = torch.zeros(position_ids.shape[1], position_ids.shape[1], dtype = torch.bool)
        for start, end in zip(starts, starts[1:]):
            mask[start:end, start:end] = True
        return forward(
            *args, attention_mask = mask.tril()[None, None], position_ids = position_ids, **kwargs
        )

    monkeypatch.setattr(attention, "forward", without_window)
    assert keeps(model) is False


def test_models_that_stay_padded(packing_module):
    keeps = _packing().packed_rows_keep_window
    assert keeps(_tiny("gemma3")) is True
    assert keeps(_tiny("gemma3", impl = "eager")) is False
    model = _tiny("gemma3")
    model.config.model_type = "gemma2"
    assert keeps(model) is False
    model = _tiny("gemma3")
    model.config.sliding_window = None
    assert keeps(model) is False


@pytest.mark.parametrize("takes, flash_on, packs", [(1, 1, "sdpa"), (0, 1, False), (1, 0, False)])
def test_long_rows_stay_padded_without_flash_attention(
    takes, flash_on, packs, packing_module, monkeypatch
):
    asked, model = [], _tiny("gemma3")

    def torch_varlen_takes(query, key, value, options, causal, window):
        asked.append((query.shape[-1], causal, window))
        return bool(takes)  # False: T4, RTX 20, Windows

    module = types.SimpleNamespace(_torch_varlen_takes = torch_varlen_takes)
    monkeypatch.setitem(sys.modules, "unsloth.utils.attention_dispatch", module)
    monkeypatch.setattr(torch.backends.cuda, "flash_sdp_enabled", lambda: bool(flash_on))
    _namespace()[HELPER](_trainer(), model)
    assert model._unsloth_packed_rows_keep_window == packs
    assert asked == [(8, True, WINDOW)] * flash_on  # head size, causal, window


def test_off_switch(packing_module, monkeypatch):
    monkeypatch.setenv("UNSLOTH_GRPO_PACK_PAST_WINDOW", "0")
    model = _tiny("gemma3")
    _namespace()[HELPER](_trainer(), model)
    assert not hasattr(model, "_unsloth_packed_rows_keep_window")


@pytest.mark.parametrize(
    "checked, now, packs",
    [("sdpa", "sdpa", True), (False, "sdpa", False), ("sdpa", "eager", False)],
)
def test_scoring_packs_long_rows_only_with_the_checked_attention(checked, now, packs):
    model = harness._Model()
    model.config = types.SimpleNamespace(sliding_window = 4, _attn_implementation = now)
    model._unsloth_packed_rows_keep_window = checked
    namespace, model, _, _ = harness._run_packed_block(model = model)
    assert any(call.packed for call in model.calls) is packs
    assert namespace["_pk_use"] is packs


def _block_compile(monkeypatch, scopes):
    import contextlib

    @contextlib.contextmanager
    def graphs_quiet(stock = False):
        scopes.append(stock)
        try:
            yield
        finally:
            scopes.append(None)

    module = types.SimpleNamespace(graphs_quiet = graphs_quiet)
    monkeypatch.setitem(sys.modules, "unsloth.models._block_compile", module)


def test_checks_that_run_once_do_not_compile(packing_module, monkeypatch):
    scopes, model = [], _tiny("gemma3")
    monkeypatch.setattr(_packing(), "_flash_takes_window", lambda *args: True, raising = False)
    _block_compile(monkeypatch, scopes)
    _namespace()[HELPER](_trainer(), model)
    assert scopes == [True, None] * 2  # the leak probe and the window check
    calls = []

    def forward(input_ids, **kwargs):
        calls.append(len(scopes) % 2 == 1)
        if calls == [True]:
            raise RuntimeError("no eager kernel")
        return input_ids

    reference = _packing().packing_reference_forward
    row = torch.zeros(1, 100, dtype = torch.long)
    assert reference(forward, input_ids = row) is row
    assert calls == [True, False]
    del calls[:]
    long = torch.zeros(1, 2049, dtype = torch.long)
    assert reference(forward, input_ids = long) is long
    assert calls == [False]


class _Counts(torch.nn.Module):
    """Scores follow the running token sum of a document; leak: of the whole packed row."""

    def __init__(self, leak = 0.0):
        super().__init__()
        self.leak = leak

    def forward(
        self,
        input_ids,
        position_ids,
        use_cache = None,
        packed_seq_lengths = None,
    ):
        total = input_ids[0].float().cumsum(0)
        starts = (position_ids[0] == 0).nonzero().flatten()
        before = torch.cat([total.new_zeros(1), total])[starts]
        document = (position_ids[0] == 0).cumsum(0) - 1
        states = total - before[document] * (1.0 - self.leak)
        return types.SimpleNamespace(logits = states[None, :, None])


def test_the_first_packed_batch_is_compared_before_anything_compiles(packing_module, monkeypatch):
    scopes = []
    _block_compile(monkeypatch, scopes)
    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)
    diff = _packing().first_packed_batch_diff
    rows = [torch.arange(1, 6), torch.tensor([3]), torch.arange(2, 40)]
    score = lambda states, ids: states[0, :, 0]
    assert diff(_Counts(), rows, [2, 1, 30], score) == 0.0
    assert scopes == [True, None]
    assert diff(_Counts(leak = 1.0), rows, [2, 1, 30], score) == 15.0  # the first row's tokens
    assert diff(_Counts(leak = 1.0), rows, [2, 1, 0], score) == 0.0  # no scored token there
    assert diff(_Counts(), rows[:2], [2, 1], score) is None  # one document
    assert (
        diff(_Counts(), rows + [torch.ones(2049, dtype = torch.long)], [2, 1, 30, 9], score) is None
    )
    monkeypatch.setenv("UNSLOTH_COMPILE_DISABLE", "1")
    assert diff(_Counts(leak = 1.0), rows, [2, 1, 30], score) is None


@pytest.mark.parametrize("fails", [False, True])
def test_the_first_check_leaves_no_weights_without_a_gradient(fails, packing_module, monkeypatch):
    """Torch <= 2.10 would reuse the weights cast here in a later pass of the same autocast."""
    _block_compile(monkeypatch, [])
    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)
    layer, x = torch.nn.Linear(4, 4), torch.ones(2, 4)

    def model(**inputs):
        layer(x)
        if fails:
            raise RuntimeError("no packed forward")
        return _Counts()(**inputs)

    rows = [torch.arange(1, 6), torch.arange(2, 40)]
    with torch.autocast("cpu", dtype = torch.bfloat16):
        with torch.no_grad():
            diff = _packing().first_packed_batch_diff(
                model, rows, [2, 30], lambda states, ids: states[0, :, 0]
            )
        layer(x).sum().backward()
    assert diff == (None if fails else 0.0)
    assert layer.weight.grad is not None and bool(layer.weight.grad.any())


@pytest.mark.parametrize("fault", [None, "training", "evaluation"])
def test_gpt_oss_must_keep_the_window_in_training_and_evaluation(
    fault, packing_module, monkeypatch
):
    monkeypatch.setattr(_packing(), "_flash_takes_window", lambda *args: True, raising = False)
    model = _tiny("gpt_oss", impl = "eager")
    attention = model.model.layers[0].self_attn
    forward = attention.forward

    def without_window(
        *args,
        attention_mask = None,
        position_ids = None,
        **kwargs,
    ):
        if attention.training == (fault == "training"):
            starts = (position_ids[0] == 0).nonzero().flatten().tolist() + [position_ids.shape[1]]
            blocks = [torch.ones(b - a, b - a).tril() for a, b in zip(starts, starts[1:])]
            seen = torch.block_diag(*blocks).bool()
            attention_mask = torch.zeros(seen.shape).masked_fill(~seen, float("-inf"))[None, None]
        return forward(*args, attention_mask = attention_mask, position_ids = position_ids, **kwargs)

    if fault is not None:
        monkeypatch.setattr(attention, "forward", without_window)
    model.train()
    _namespace()[HELPER](_trainer(), model)
    assert model._unsloth_packed_rows_keep_window == ("eager" if fault is None else False)
    assert model.training and attention.training


def _mixes_documents(attention, when):
    forward = attention.forward

    def mixing(
        *args,
        attention_mask = None,
        **kwargs,
    ):
        if when(attention):
            length = kwargs["position_embeddings"][0].shape[-2]
            seen = torch.ones(length, length).tril().bool()
            if attention.sliding_window:
                seen = seen.triu(1 - attention.sliding_window)
            attention_mask = torch.zeros(seen.shape).masked_fill(~seen, float("-inf"))[None, None]
        return forward(*args, attention_mask = attention_mask, **kwargs)

    return mixing


def test_gpt_oss_with_an_older_unsloth_zoo_is_not_packed(packing_module, monkeypatch):
    monkeypatch.setattr(_packing(), "_flash_takes_window", lambda *args: True, raising = False)
    model = _tiny("gpt_oss", impl = "eager").train()
    for layer in model.model.layers:
        monkeypatch.setattr(
            layer.self_attn, "forward", _mixes_documents(layer.self_attn, lambda attention: True)
        )
    _namespace()[HELPER](_trainer(), model)
    assert model._unsloth_seq_packing_grad_ok is False
    assert model._unsloth_seq_packing_nograd_ok is False
    assert not getattr(model, "_unsloth_packed_rows_keep_window", False)


def test_gpt_oss_that_mixes_documents_only_in_training_keeps_long_rows_padded(
    packing_module, monkeypatch
):
    monkeypatch.setattr(_packing(), "_flash_takes_window", lambda *args: True, raising = False)
    model = _tiny("gpt_oss", impl = "eager").train()
    for layer in model.model.layers:
        monkeypatch.setattr(
            layer.self_attn, "forward", _mixes_documents(layer.self_attn, lambda a: a.training)
        )
    _namespace()[HELPER](_trainer(), model)
    assert model._unsloth_packed_rows_keep_window is False


@pytest.mark.parametrize(
    "card, packs",
    [
        ({}, True),
        ({"dtype": torch.float16}, False),
        ({"capability": (7, 5)}, False),
        ({"dtype": torch.float16, "capability": (7, 5)}, False),
        ({"flash": False}, False),
        ({"hip": "7.0"}, False),
    ],
    ids = ["bf16 and flash", "float16", "bf16 without flash", "T4", "flash off", "ROCm"],
)
def test_gpt_oss_packs_long_rows_only_on_cards_where_it_was_measured(
    card, packs, packing_module, monkeypatch
):
    monkeypatch.setattr(torch.version, "hip", card.get("hip"))
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda *args: card.get("capability", (8, 6))
    )
    monkeypatch.setattr(torch.backends.cuda, "flash_sdp_enabled", lambda: card.get("flash", True))
    packing, model = _packing(), _tiny("gpt_oss", impl = "eager")
    dtype = card.get("dtype", torch.bfloat16)
    assert packing._flash_takes_window(model.config, torch.device("cuda:0"), dtype) is packs
    takes = packing._flash_takes_window
    monkeypatch.setattr(
        packing,
        "_flash_takes_window",
        lambda config, *args: takes(config, torch.device("cuda:0"), dtype),
    )
    _namespace()[HELPER](_trainer(), model)
    assert model._unsloth_packed_rows_keep_window == ("eager" if packs else False)


@pytest.mark.parametrize(
    "impl, targets, longest",
    [
        ("flex_attention", [40, 33, 30, 34], 79),
        ("flex_attention", [40, 9, 30, 8], 222),
        ("sdpa", [40, 33, 30, 34], 222),
    ],
)
def test_the_uncompiled_check_packs_few_rows_when_its_scores_are_dense(
    impl, targets, longest, packing_module, monkeypatch
):
    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)
    packing, model = _packing(), _tiny("mistral")
    model.config._attn_implementation = impl
    monkeypatch.setitem(
        sys.modules, "unsloth.models._block_compile", types.SimpleNamespace(graphs_quiet = None)
    )
    monkeypatch.setattr(packing, "uncompiled", torch.no_grad)
    asked = []

    def forward(
        input_ids,
        packed_seq_lengths = None,
        **kwargs,
    ):
        asked.append(input_ids.shape[1])
        logits = torch.zeros(1, input_ids.shape[1], 4)
        if packed_seq_lengths is not None:
            logits[0, -3] = 2.0
        return types.SimpleNamespace(logits = logits)

    rows = [torch.arange(n) for n in (90, 41, 53, 38)]
    forward.config = model.config
    diff = packing.first_packed_batch_diff(
        forward, rows, targets, lambda states, ids: states[..., 0]
    )
    assert diff == 0.0 and max(asked) == longest
