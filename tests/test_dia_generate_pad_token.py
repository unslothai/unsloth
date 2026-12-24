# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Dia (#2560) and T5 generation keep their own pad token instead of EOS."""

import ast
import copy
import inspect
import os
from contextlib import nullcontext
from importlib.metadata import version as installed_version
from pathlib import Path
from types import SimpleNamespace

from packaging.version import Version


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


def _captured_generate_kwargs(config, **generate_kwargs):
    # A FlashAttention text config takes the delegate branch, which hands kwargs straight to _old_generate.
    config.architectures = ["DiaForConditionalGeneration"]
    config._attn_implementation = "flash_attention_2"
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
        "_set_generate_param": _load_function(
            "_set_generate_param", {}, VISION_PATH.with_name("_utils.py")
        ),
        "_copy_generation_config": _load_function(
            "_copy_generation_config", {"copy": copy}, VISION_PATH.with_name("_utils.py")
        ),
        "_is_text_seq2seq_config": lambda config: config.model_type == "t5",
    }
    fast_generate = _load_function("unsloth_base_fast_generate", namespace)
    captured = {}

    class Model:
        def forward(self, input_ids = None):
            return input_ids

        def _old_generate(self, *args, **kwargs):
            captured.update(kwargs)

    Model.config = config
    fast_generate(Model(), input_ids = _FakeTensor(), **generate_kwargs)
    return captured


# Not DiaConfig: Dia needs transformers >= 4.53, the floor is 4.52.4. Ids sit at the top level before 5, on decoder_config from 5.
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


def test_dia_pad_beats_a_pad_on_the_callers_generation_config():
    generation_config = SimpleNamespace(pad_token_id = 7)
    captured = _captured_generate_kwargs(_dia_config(), generation_config = generation_config)
    assert "pad_token_id" not in captured
    assert captured["generation_config"].pad_token_id == 1025
    assert generation_config.pad_token_id == 7


def test_t5_pad_beats_a_pad_on_the_callers_generation_config():
    config = SimpleNamespace(model_type = "t5", eos_token_id = 1, pad_token_id = 0)
    generation_config = SimpleNamespace(pad_token_id = 7)
    captured = _captured_generate_kwargs(config, generation_config = generation_config)
    assert "pad_token_id" not in captured
    assert captured["generation_config"].pad_token_id == 0
    assert generation_config.pad_token_id == 7


def test_other_models_keep_a_pad_on_the_callers_generation_config():
    config = SimpleNamespace(model_type = "csm", eos_token_id = [2, 3], pad_token_id = 0)
    captured = _captured_generate_kwargs(config, generation_config = SimpleNamespace(pad_token_id = 7))
    assert captured["generation_config"].pad_token_id == 7
