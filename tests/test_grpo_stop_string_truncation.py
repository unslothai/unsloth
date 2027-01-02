# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import importlib.util
import re
import types

import pytest

EOS, PAD = 2, 0


def _trl_method_source(name, module = "grpo_trainer"):
    spec = importlib.util.find_spec(f"trl.trainer.{module}")
    if spec is None or spec.origin is None:
        pytest.skip("trl is not installed")
    with open(spec.origin, "r", encoding = "utf-8") as fh:
        source = fh.read()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(source, node)
    pytest.skip(f"this trl has no {module}.{name}")


def _transform(name, module = "grpo_trainer"):
    from unsloth.models import rl_replacements
    if module == "rloo_trainer":
        return getattr(
            rl_replacements, "rloo_trainer_truncation_check", lambda name, function: function
        )
    return {
        "_generate": rl_replacements.grpo_trainer__generate,
        "_generate_and_score_completions": rl_replacements.grpo_trainer__generate_and_score_completions,
    }[name]


def _trainer(
    max_completion_length,
    max_model_len = None,
    via_vllm_generation = False,
):
    trainer = types.SimpleNamespace(max_completion_length = max_completion_length, use_vllm = False)
    if max_model_len is not None:
        model_config = types.SimpleNamespace(max_model_len = max_model_len)
        llm = types.SimpleNamespace(llm_engine = types.SimpleNamespace(model_config = model_config))
        trainer.use_vllm = True
        if via_vllm_generation:  # TRL 0.28+ keeps the engine on VLLMGeneration
            trainer.vllm_generation = types.SimpleNamespace(llm = llm)
        else:
            trainer.llm = llm
    return trainer


def _is_truncated(
    name,
    completions,
    trainer,
    prompts = None,
    module = "grpo_trainer",
):
    from unsloth.models import rl_replacements

    source = _transform(name, module)(name, _trl_method_source(name, module))
    if "eos_and_pad" not in source:
        pytest.skip("this trl does not detect truncation from the last token")
    match = re.search(r"is_truncated = torch\.tensor\(([^\n]*), device=device\)", source)
    assert match is not None
    if prompts is None:
        prompts = [[7] * 4 for _ in completions]
    namespace = {
        "self": trainer,
        "eos_and_pad": [EOS, PAD],
        "completion_ids": completions,
        "completion_ids_list": completions,
        "prompt_ids": prompts,
        "prompt_ids_list": prompts,
    }
    helper = getattr(rl_replacements, "_unsloth_grpo_is_truncated", None)
    if helper is not None:
        namespace["_unsloth_grpo_is_truncated"] = helper
    return list(eval(match.group(1), namespace))


NAMES = ["_generate", "_generate_and_score_completions"]


@pytest.mark.parametrize("name", NAMES)
def test_only_length_exhausted_completions_without_eos_are_truncated(name):
    completions = [
        [5] * 85,
        [5] * 128,
        [5] * 127 + [EOS],
        [5] * 127 + [PAD],
        [5] * 40 + [EOS],
    ]
    assert _is_truncated(name, completions, _trainer(128)) == [False, True, False, False, False]
    assert _is_truncated(name, completions, _trainer(None)) == [True, True, False, False, False]


@pytest.mark.parametrize("via_vllm_generation", [False, True])
@pytest.mark.parametrize("name", NAMES)
def test_completion_cut_by_vllm_context_is_truncated(name, via_vllm_generation):
    completions = [
        [5] * 32,  # 480 + 32 reaches the 512 context
        [5] * 10,  # stop string at 490 < 512: not truncated
        [5] * 10,
        [5] * 31 + [EOS],  # EOS exactly at the context limit is a normal stop
        [5] * 128,
    ]
    prompts = [[7] * 480, [7] * 480, [7] * 20, [7] * 480, [7] * 20]
    trainer = _trainer(128, max_model_len = 512, via_vllm_generation = via_vllm_generation)
    assert _is_truncated(name, completions, trainer, prompts) == [True, False, False, False, True]
    # HF generate has no context cap.
    assert _is_truncated(name, completions, _trainer(128), prompts) == [
        False,
        False,
        False,
        False,
        True,
    ]


def _server_trainer(
    max_completion_length,
    vllm_max_model_length = None,
    vlm = False,
):
    text = types.SimpleNamespace(max_position_embeddings = 512)
    config = types.SimpleNamespace(text_config = text) if vlm else text
    return types.SimpleNamespace(
        max_completion_length = max_completion_length,
        use_vllm = True,
        vllm_mode = "server",
        llm = None,
        vllm_generation = types.SimpleNamespace(llm = None, vllm_client = object()),
        args = types.SimpleNamespace(vllm_max_model_length = vllm_max_model_length),
        model = types.SimpleNamespace(config = config),
    )


@pytest.mark.parametrize(
    "server",
    [
        {"vllm_max_model_length": 512},
        {"vllm_max_model_length": None},
        {"vllm_max_model_length": -1},
        {"vllm_max_model_length": None, "vlm": True},
    ],
    ids = ["vllm_max_model_length", "max_position_embeddings", "vllm_auto_length", "vlm_text_config"],
)
@pytest.mark.parametrize("name", NAMES)
def test_completion_cut_by_server_context_is_truncated(name, server):
    completions = [
        [5] * 32,  # 480 + 32 = 512
        [5] * 10,
        [5] * 31 + [EOS],
        [5] * 128,
    ]
    prompts = [[7] * 480, [7] * 480, [7] * 480, [7] * 20]
    trainer = _server_trainer(128, **server)
    assert _is_truncated(name, completions, trainer, prompts) == [True, False, False, True]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("status", [200, 404])
def test_server_mode_reads_the_served_max_model_len_once(name, status, monkeypatch):
    import requests

    calls = []

    def fake_get(url, timeout = None):
        calls.append(url)
        return types.SimpleNamespace(
            status_code = status, json = lambda: {"data": [{"max_model_len": 500}]}
        )

    monkeypatch.setattr(requests, "get", fake_get)
    trainer = _server_trainer(128)  # max_position_embeddings = 512
    trainer.args.vllm_server_base_url = None
    trainer.args.vllm_server_host, trainer.args.vllm_server_port = "10.0.0.1", 8000
    completions = [[5] * 20, [5] * 20, [5] * 19 + [EOS]]
    prompts = [[7] * 480, [7] * 470, [7] * 480]
    # 480 + 20 reaches the served 500, but not the 404 fallback of 512.
    expected = [status == 200, False, False]
    assert _is_truncated(name, completions, trainer, prompts) == expected
    assert _is_truncated(name, completions, trainer, prompts) == expected
    assert calls == ["http://10.0.0.1:8000/v1/models"]


@pytest.mark.parametrize("name", NAMES)
def test_rloo_matches_grpo_truncation(name):
    from unsloth.models import rl_replacements

    assert rl_replacements._unsloth_grpo_is_truncated.__name__ in "\n".join(
        rl_replacements.RL_PRE_ITEMS["rloo_trainer"]
    )
    completions = [[5] * 85, [5] * 128, [5] * 40 + [EOS], [5] * 32]
    prompts = [[7] * 20, [7] * 20, [7] * 20, [7] * 480]
    trainer = _trainer(128, max_model_len = 512)
    assert _is_truncated(name, completions, trainer, prompts, module = "rloo_trainer") == [
        False,
        True,
        False,
        True,
    ]


@pytest.mark.parametrize("module", ["grpo_trainer", "rloo_trainer"])
@pytest.mark.parametrize("name", NAMES)
def test_time_limit_truncates_short_native_completions(name, module):
    trainer = _trainer(128)
    trainer.generation_config = types.SimpleNamespace(max_time = 5.0, stop_strings = None)
    rows = [[5] * 6, [5, EOS], [5, PAD], [5] * 128]
    assert _is_truncated(name, rows, trainer, module = module) == [True, False, False, True]
    # Stop ids given in generation_kwargs end an answer normally.
    for stops in ([EOS, 5], 5):
        trainer.generation_config.eos_token_id = stops
        assert _is_truncated(name, [[9] * 6, [9, 5]], trainer, module = module) == [True, False]
    trainer.generation_config.eos_token_id = EOS
    # A time budget alone cannot disambiguate successful stop strings or a custom generator.
    trainer.generation_config.stop_strings = ["END"]
    assert _is_truncated(name, rows, trainer, module = module) == [False, False, False, True]
    trainer.generation_config.stop_strings = None
    trainer.rollout_func = lambda *a: None
    assert _is_truncated(name, rows, trainer, module = module) == [False, False, False, True]
