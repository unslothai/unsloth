# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import os
import types

import pytest

torch = pytest.importorskip("torch")

# By path: importing unsloth needs an accelerator.
_PATH = os.path.join(os.path.dirname(__file__), "..", "unsloth", "models", "_block_compile.py")
_SPEC = importlib.util.spec_from_file_location("_u_block_compile_unpadded_gemma4", _PATH)
M = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(M)


@pytest.fixture(autouse = True)
def _block_env(monkeypatch):
    for key in ("UNSLOTH_BLOCK_COMPILE", "UNSLOTH_COMPILE_DISABLE", "UNSLOTH_FORCE_FLOAT32"):
        monkeypatch.delenv(key, raising = False)


def _mask(plain):
    mask = torch.ones(2, 1, 6, 6, dtype = torch.bool)
    for name, flag in zip(M._MASK_FLAG_ATTRS, (plain, False, False)):
        setattr(mask, name, flag)
    return mask


def _settled(layer, plain):
    mask = _mask(plain)
    M._settle_mask_flags(layer, {"attention_mask": mask}, torch.zeros(2, 6, 4))
    return getattr(mask, M._MASK_FLAG_ATTRS[0])


def test_after_padded_batches_an_unpadded_one_brings_no_new_flag():
    layer = types.SimpleNamespace()
    assert [_settled(layer, plain) for plain in (False, True, False, True)] == [False] * 4


def test_a_run_without_padding_keeps_the_fast_path():
    layer = types.SimpleNamespace()
    # Both graphs exist after batch three.
    assert [_settled(layer, plain) for plain in (True, True, False, True, False)] == [
        True,
        True,
        False,
        True,
        False,
    ]


@pytest.mark.skipif(
    not M._torch_supported(), reason = "decoder layers are compiled from torch 2.7 on"
)
def test_tiny_gemma4_compiles_nothing_at_the_first_unpadded_batch(monkeypatch):
    pytest.importorskip("triton")  # without it Unsloth turns torch.compile off
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Gemma4TextConfig"):
        pytest.skip("this transformers has no Gemma 4")
    pytest.importorskip("unsloth_zoo")
    from torch._dynamo.testing import CompileCounter
    from transformers.models.gemma4 import modeling_gemma4
    from unsloth.models import _block_compile as B

    # Unsloth-loaded models compile the mask builder, so unpadded batches get a mask, not None.
    name = "create_sliding_window_causal_mask"
    builder = torch.compile(getattr(modeling_gemma4, name), backend = "eager", dynamic = True)
    monkeypatch.setattr(modeling_gemma4, name, builder)
    marks, settle = [], B._settle_mask_flags

    def settle_and_note(layer, kwargs, hidden_states):
        mask = kwargs["attention_mask"]
        if not getattr(mask, B._MATERIALISED_ATTR, False):
            marks.append(getattr(mask, B._MASK_FLAG_ATTRS[0]))
        settle(layer, kwargs, hidden_states)

    monkeypatch.setattr(B, "_settle_mask_flags", settle_and_note)
    # A copy of this module that an earlier test loaded by path may have wrapped the attention already.
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    router = ALL_ATTENTION_FUNCTIONS["sdpa"]
    while B._BAND_CHECK[0] is None and getattr(router, "_unsloth_block_band", False):
        router = router.__wrapped__
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "sdpa", router)
    monkeypatch.setattr(B, "_BAND_CHECK", list(B._BAND_CHECK))

    config = transformers.Gemma4TextConfig(
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        layer_types = ["sliding_attention", "full_attention"],
        num_attention_heads = 2,
        num_key_value_heads = 2,
        head_dim = 16,
        global_head_dim = 16,
        vocab_size = 64,
        vocab_size_per_layer_input = 64,
        hidden_size_per_layer_input = 8,
        num_kv_shared_layers = 0,
        sliding_window = 64,
        pad_token_id = 0,
    )
    torch._dynamo.reset()
    model = transformers.Gemma4ForCausalLM(config).float().train()
    counter, real = CompileCounter(), torch.compile
    with monkeypatch.context() as patch:
        patch.setattr(B, "_CUDAGRAPH_MODE", "off")
        patch.setattr(torch.cuda, "is_available", lambda: True)
        patch.setattr(
            torch,
            "compile",
            lambda fn, **kwargs: real(fn, backend = counter, fullgraph = False, dynamic = None),
        )
        B.patch_block_compile(model)

    def step(lengths):
        length = max(lengths)
        mask = (torch.arange(length)[None] < torch.tensor(lengths)[:, None]).long()
        ids = torch.randint(3, 64, (2, length)) * mask
        labels = ids.masked_fill(mask == 0, -100)
        model(input_ids = ids, attention_mask = mask, labels = labels, use_cache = False).loss.backward()

    for lengths in ([20, 13], [18, 25]):
        step(lengths)
    before = counter.frame_count
    assert before and not any(marks)
    for lengths in ([22, 22], [27, 20], [24, 24]):
        step(lengths)
    torch._dynamo.reset()
    assert any(marks)
    assert counter.frame_count == before
