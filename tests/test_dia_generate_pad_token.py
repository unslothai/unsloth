# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import copy
import inspect
import os
from contextlib import nullcontext
from importlib.metadata import version as installed_version
from pathlib import Path
from types import SimpleNamespace

import pytest
from packaging.version import Version
from transformers import BartConfig, GenerationConfig, LlamaConfig, T5Config


VISION_PATH = Path(__file__).parents[1] / "unsloth" / "models" / "vision.py"


def _load_function(
    name,
    namespace,
    path = VISION_PATH,
):
    tree = ast.parse(path.read_text(encoding = "utf-8"))
    function = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name
    )
    exec(compile(ast.Module(body = [function], type_ignores = []), str(path), "exec"), namespace)
    return namespace[name]


class _FakeTensor:
    shape = (1, 3)

    def to(self, dtype):
        return self


def _captured_generate_kwargs(
    config,
    rollout = False,
    model_generation_config = None,
    tokenizer = None,
    **generate_kwargs,
):
    namespace = {
        "torch": SimpleNamespace(
            Tensor = _FakeTensor,
            bfloat16 = "bfloat16",
            float16 = "float16",
            inference_mode = nullcontext,
            autocast = lambda **kwargs: nullcontext(),
        ),
        "os": os,
        "inspect": inspect,
        "FastBaseModel": SimpleNamespace(for_inference = lambda model: None),
        "_router_logits_off_for_generate": lambda model, kwargs: None,
        "dtype_from_config": lambda config: "bfloat16",
        "_get_dtype": lambda dtype: dtype,
        "_get_inference_mode_context_manager": lambda model: nullcontext(),
        "_lora_fold_generate": lambda model, args, kwargs: nullcontext(),
        "_unsloth_generate_accepts_kwarg": lambda model, name: False,
        "NUM_LOGITS_TO_KEEP": {"DiaForConditionalGeneration": None},
        "DEVICE_TYPE_TORCH": "cuda",
        "Version": Version,
        "transformers_version": installed_version("transformers"),
        "_uses_flash_attention_for_generation": lambda config: True,
        "_clear_generation_caches": lambda model: None,
        "_prompt_compile": SimpleNamespace(PromptPass = lambda *args: nullcontext()),
        "_set_generate_param": _load_function(
            "_set_generate_param", {"copy": copy}, VISION_PATH.with_name("_utils.py")
        ),
        "_own_pad_token_id": _load_function(
            "_own_pad_token_id", {}, VISION_PATH.with_name("_utils.py")
        ),
        "_decode_graphs": SimpleNamespace(rl_generating = lambda: rollout),
        "_is_text_seq2seq_config": _load_function(
            "_is_text_seq2seq_config", {"_multimodal_auto_classes": lambda: ()}
        ),
    }
    fast_generate = _load_function("unsloth_base_fast_generate", namespace)
    captured = {}

    class Model:
        def forward(self, input_ids = None):
            return input_ids

        def _old_generate(self, *args, **kwargs):
            captured.update(kwargs)

    Model.config = config
    Model.generation_config = model_generation_config
    Model._saved_temp_tokenizer = tokenizer
    fast_generate(Model(), input_ids = _FakeTensor(), **generate_kwargs)
    return captured


# Not DiaConfig, which needs transformers >= 4.53; ids moved to decoder_config in 5.
def _legacy_dia_config():
    return SimpleNamespace(
        model_type = "dia", pad_token_id = 1025, eos_token_id = 1024, decoder_config = SimpleNamespace()
    )


def _dia_config():
    return SimpleNamespace(
        model_type = "dia",
        pad_token_id = None,
        eos_token_id = None,
        decoder_config = SimpleNamespace(pad_token_id = 1025, eos_token_id = 1024),
    )


def test_dia_defaults_to_its_audio_pad_token():
    assert _captured_generate_kwargs(_legacy_dia_config())["pad_token_id"] == 1025
    assert _captured_generate_kwargs(_dia_config())["pad_token_id"] == 1025


def test_dia_explicit_pad_token_id_wins():
    assert _captured_generate_kwargs(_dia_config(), pad_token_id = 7)["pad_token_id"] == 7


def test_other_models_still_default_to_eos():
    config = SimpleNamespace(model_type = "csm", eos_token_id = [2, 3], pad_token_id = 0)
    assert _captured_generate_kwargs(config)["pad_token_id"] == 2


@pytest.mark.parametrize(
    "config, expected",
    [
        (_legacy_dia_config(), 1025),
        (_dia_config(), 1025),
        (T5Config(), 0),
        (T5Config(pad_token_id = None), 7),
        (BartConfig(), 7),
        (LlamaConfig(pad_token_id = 0), 7),
    ],
)
def test_only_rollouts_replace_the_tokenizer_pad(config, expected):
    caller = GenerationConfig(pad_token_id = 7)
    for rollout in (True, False, True):
        captured = _captured_generate_kwargs(config, rollout, generation_config = caller)
        assert "pad_token_id" not in captured
        assert captured["generation_config"].pad_token_id == (expected if rollout else 7)
        assert caller.pad_token_id == 7
    explicit = _captured_generate_kwargs(config, True, generation_config = caller, pad_token_id = 11)
    assert explicit["pad_token_id"] == 11


@pytest.mark.parametrize(
    "pad, eos, expected",
    [(0, [2, 5], 0), (7, 2, 7), (None, 2, 2), (5, [2, 5], 2), (-1, 2, 2), (32000, 2, 2)],
)
def test_the_models_own_pad_is_used_unless_the_mask_cannot_come_from_it(pad, eos, expected):
    own = GenerationConfig(eos_token_id = eos)
    own.pad_token_id = pad  # -1 as some checkpoints have it
    config = LlamaConfig(eos_token_id = eos, vocab_size = 32000)
    options = dict(model_generation_config = own)
    assert _captured_generate_kwargs(config, **options)["pad_token_id"] == expected
    assert _captured_generate_kwargs(config, pad_token_id = 8, **options)["pad_token_id"] == 8
    caller = GenerationConfig(pad_token_id = 9)
    captured = _captured_generate_kwargs(config, generation_config = caller, **options)
    assert captured["generation_config"].pad_token_id == 9 and "pad_token_id" not in captured


def _tokenizer(
    pad,
    eos = 2,
    bos = 1,
):
    return SimpleNamespace(pad_token_id = pad, eos_token_id = eos, bos_token_id = bos)


@pytest.mark.parametrize(
    "tokenizer, expected",
    [
        (_tokenizer(9), 9),
        (SimpleNamespace(tokenizer = _tokenizer(9)), 9),  # a processor
        (_tokenizer(None), 7),
        (_tokenizer(2), 2),  # tokenizer.pad_token = tokenizer.eos_token
        (_tokenizer(5), 2),  # in the model's list of EOS
        (_tokenizer(1), 2),  # BOS starts every prompt
        (_tokenizer(32000), 2),
    ],
)
def test_the_pad_in_the_batch_is_the_tokenizers(tokenizer, expected):
    own = GenerationConfig(eos_token_id = [2, 5], pad_token_id = 7)
    options = dict(model_generation_config = own, tokenizer = tokenizer)
    config = LlamaConfig(eos_token_id = [2, 5], vocab_size = 32000)
    assert _captured_generate_kwargs(config, **options)["pad_token_id"] == expected


def test_other_encoder_decoders_still_default_to_eos():
    config = SimpleNamespace(model_type = "whisper", is_encoder_decoder = True, eos_token_id = 2)
    options = dict(model_generation_config = GenerationConfig(pad_token_id = 7, eos_token_id = 2))
    assert _captured_generate_kwargs(config, **options)["pad_token_id"] == 2
    assert (
        _captured_generate_kwargs(config, tokenizer = _tokenizer(9), **options)["pad_token_id"] == 2
    )
