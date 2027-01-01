# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast
import inspect
import os
import re
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RL_REPLACEMENTS = os.path.join(ROOT, "unsloth", "models", "rl_replacements.py")

# TRL 1.20.0 `GRPOTrainer._tokenize_prompts`, verbatim.
TRL_SOURCE = 'def _tokenize_prompts(self, prompts: list):\n    """Tokenize prompts and extract images/multimodal fields for generation."""\n    if is_conversational({"prompt": prompts[0]}):\n        # Normalize string content to content blocks for VLM processors that don\'t handle plain strings.\n        if self._is_vlm:\n            prompts = [prepare_multimodal_messages(prompt) for prompt in prompts]\n\n        # Extract images from messages for VLM support\n        images = []\n        has_images = False\n        for prompt in prompts:\n            prompt_images = []\n            for message in prompt:\n                if isinstance(message["content"], list):\n                    for part in message["content"]:\n                        if part["type"] == "image":\n                            prompt_images.append(part["image"])\n                            has_images = True\n            images.append(prompt_images if prompt_images else None)\n        images = images if has_images else None\n\n        if self.environment_factories is not None:\n            # Tools differ per example across environments, so render each prompt with its own tool schema.\n            prompt_ids = []\n            multimodal_fields = {}\n            for prompt, name in zip(prompts, self._batch_environments, strict=True):\n                tokenized = self.processing_class.apply_chat_template(\n                    conversation=[prompt],\n                    tools=self._env_tools[name] or None,  # `or None`: Llama bug: tool boilerplate for tools=[]\n                    chat_template=self.chat_template,\n                    add_generation_prompt=True,\n                    tokenize=True,\n                    return_dict=True,\n                    **self.chat_template_kwargs,\n                )\n                prompt_ids.append(tokenized["input_ids"][0])\n                # For VLMs, the processor returns extra multimodal fields (pixel_values, image_grid_thw, etc.)\n                for k, v in tokenized.items():\n                    if k not in ("input_ids", "attention_mask"):\n                        multimodal_fields.setdefault(k, []).append(v)\n            # Merge the per-prompt fields so the result matches the single batched `apply_chat_template` call used\n            # when there are no environments: image fields (pixel_values, image_grid_thw, ...) are flattened over\n            # patches/images and concatenated; per-token fields (e.g. token_type_ids) stay batched per prompt.\n            multimodal_fields = {\n                k: torch.cat(v) if isinstance(v[0], torch.Tensor) else [row for prompt_v in v for row in prompt_v]\n                for k, v in multimodal_fields.items()\n            }\n            return prompt_ids, images, multimodal_fields\n\n        # Workaround for a bug in transformers 5.3.0 where some processors (e.g. Qwen2.5-VL) crash on\n        # batched unpadded input (transformers#44514).\n        # Fixed in transformers 5.4.0 (transformers#44563).\n        needs_padding_workaround = Version("5.3.0") <= Version(transformers.__version__) < Version("5.4.0")\n        tokenized = self.processing_class.apply_chat_template(\n            conversation=prompts,\n            tools=self.tools or None,  # `or None`: Llama bug: it renders tool boilerplate for tools=[]\n            chat_template=self.chat_template,\n            add_generation_prompt=True,\n            tokenize=True,\n            return_dict=True,\n            return_tensors=None,  # Pixtral defaults to tensors, which fails on prompts of different lengths (#8853)\n            **({"padding": True} if needs_padding_workaround else {}),\n            **self.chat_template_kwargs,\n        )\n        if needs_padding_workaround:\n            # Unpad input_ids: remove padding tokens using attention_mask to get per-sequence lists\n            prompt_ids = [\n                [tok for tok, m in zip(ids, mask, strict=True) if m]\n                for ids, mask in zip(tokenized["input_ids"], tokenized["attention_mask"], strict=True)\n            ]\n        else:\n            prompt_ids = tokenized["input_ids"]\n        # For VLMs, the processor returns extra multimodal fields (pixel_values, image_grid_thw, etc.)\n        multimodal_fields = {k: v for k, v in tokenized.items() if k not in ("input_ids", "attention_mask")}\n    else:\n        # Pixtral defaults to tensors, which fails on prompts of different lengths (#8853)\n        prompt_ids = self.processing_class(text=prompts, return_tensors=None)["input_ids"]\n        images = None\n        multimodal_fields = {}\n    return prompt_ids, images, multimodal_fields'

TRL_119_TEXT = 'self.processing_class(text=prompts)["input_ids"]'
TRL_120_TEXT = 'self.processing_class(text=prompts, return_tensors=None)["input_ids"]'
TRL_SOURCE_119 = TRL_SOURCE.replace(TRL_120_TEXT, TRL_119_TEXT)
assert TRL_119_TEXT in TRL_SOURCE_119

TEXTS = ["Hi", "What is the sum of seventeen and twenty five, step by step?"]
# As parts: the processors of Transformers 5.5 take no plain string.
CONVERSATIONS = [[{"role": "user", "content": [{"type": "text", "text": t}]}] for t in TEXTS]


def _load_edit():
    src = open(RL_REPLACEMENTS, encoding = "utf-8").read()
    keep = [
        node
        for node in ast.parse(src).body
        if isinstance(node, ast.FunctionDef)
        and node.name in ("grpo_trainer__tokenize_prompts", "_unsloth_prompt_no_padding_kwargs")
    ]
    assert (
        len(keep) == 2
    ), "grpo_trainer__tokenize_prompts / _unsloth_prompt_no_padding_kwargs missing"
    ns = {"inspect": inspect, "re": re}
    exec(compile(ast.Module(body = keep, type_ignores = []), RL_REPLACEMENTS, "exec"), ns)
    return ns


def _method(source, ns):
    import torch
    import transformers
    from packaging.version import Version
    from trl.data_utils import is_conversational, prepare_multimodal_messages

    params = list(inspect.signature(prepare_multimodal_messages).parameters.values())
    if len(params) > 1 and params[1].default is inspect.Parameter.empty:
        pytest.skip(
            reason = "this TRL's prepare_multimodal_messages needs images; the test runs TRL 1.20's source"
        )
    g = dict(
        torch = torch,
        transformers = transformers,
        Version = Version,
        is_conversational = is_conversational,
        prepare_multimodal_messages = prepare_multimodal_messages,
        _unsloth_prompt_no_padding_kwargs = ns["_unsloth_prompt_no_padding_kwargs"],
    )
    exec(compile(source, "<_tokenize_prompts>", "exec"), g)
    return g["_tokenize_prompts"]


def _trainer(processing_class, is_vlm):
    return types.SimpleNamespace(
        processing_class = processing_class,
        _is_vlm = is_vlm,
        environment_factories = None,
        tools = None,
        chat_template = None,
        chat_template_kwargs = {},
    )


def test_edit_rewrites_both_tokenize_calls():
    ns = _load_edit()
    edited = ns["grpo_trainer__tokenize_prompts"]("_tokenize_prompts", TRL_SOURCE)
    assert (
        "**_unsloth_prompt_no_padding_kwargs(self.processing_class, self.chat_template_kwargs, needs_padding_workaround),"
        in edited
    )
    assert (
        edited.count("**self.chat_template_kwargs")
        == TRL_SOURCE.count("**self.chat_template_kwargs") - 1
    )
    assert (
        'self.processing_class(text=prompts, return_tensors=None, padding=False)["input_ids"]'
        in edited
    )
    assert ns["grpo_trainer__tokenize_prompts"]("_generate", TRL_SOURCE) == TRL_SOURCE
    assert ns["grpo_trainer__tokenize_prompts"]("_tokenize_prompts", edited) == edited
    edited_119 = ns["grpo_trainer__tokenize_prompts"]("_tokenize_prompts", TRL_SOURCE_119)
    assert (
        'self.processing_class(text=prompts, return_tensors=None, padding=False)["input_ids"]'
        in edited_119
    )
    assert ns["grpo_trainer__tokenize_prompts"]("_tokenize_prompts", edited_119) == edited_119


def test_tokenizer_gets_padding_false():
    ns = _load_edit()
    f = ns["_unsloth_prompt_no_padding_kwargs"]
    assert f(object()) == {"padding": False}
    assert f(object(), {"enable_thinking": False}) == {"enable_thinking": False, "padding": False}
    assert f(object(), {"padding": "longest"}) == {"padding": "longest"}
    assert f(object(), {"enable_thinking": False}, True) == {
        "padding": True,
        "enable_thinking": False,
    }


@pytest.fixture(scope = "module")
def gemma4_processor():
    transformers = pytest.importorskip("transformers")
    try:
        processor = transformers.AutoProcessor.from_pretrained(
            "trl-internal-testing/tiny-Gemma4ForConditionalGeneration"
        )
    except Exception as e:
        pytest.skip(
            reason = f"tiny Gemma 4 processor unavailable (offline or no Gemma 4 in transformers): {e}"
        )
    if not isinstance(processor, transformers.ProcessorMixin):
        pytest.skip(
            reason = "this transformers loads Gemma 4 as a bare tokenizer, which does not pad by default"
        )
    return processor


@pytest.mark.parametrize(
    "conversational, trl_source",
    [(True, TRL_SOURCE), (False, TRL_SOURCE), (False, TRL_SOURCE_119)],
    ids = ["chat", "text-1.20", "text-1.19"],
)
def test_gemma4_prompts_come_back_unpadded(gemma4_processor, conversational, trl_source):
    ns = _load_edit()
    tok = gemma4_processor.tokenizer
    prompts = CONVERSATIONS if conversational else TEXTS
    if conversational:
        solo = [
            gemma4_processor.apply_chat_template(
                conversation = [c],
                add_generation_prompt = True,
                tokenize = True,
                return_dict = True,
                return_tensors = None,
            )["input_ids"][0]
            for c in CONVERSATIONS
        ]
    else:
        solo = [gemma4_processor(text = [t], return_tensors = None)["input_ids"][0] for t in TEXTS]
    assert len(solo[0]) < len(solo[1])

    stock = _method(trl_source, ns)(_trainer(gemma4_processor, True), prompts)[0]
    edited_src = ns["grpo_trainer__tokenize_prompts"]("_tokenize_prompts", trl_source)
    edited = _method(edited_src, ns)(_trainer(gemma4_processor, True), prompts)[0]

    if tok.pad_token_id not in stock[0]:
        pytest.skip(reason = "this transformers' Gemma 4 processor does not pad by default")
    assert [list(x) for x in edited] == [list(x) for x in solo]
    assert all(tok.pad_token_id not in x for x in edited)


def test_gemma4_user_processor_kwargs_are_merged(gemma4_processor):
    """chat_template_kwargs carrying its own processor_kwargs must not be passed twice (TypeError)."""
    ns = _load_edit()
    user = {"processor_kwargs": {"images_kwargs": {}}}
    trainer = _trainer(gemma4_processor, True)
    trainer.chat_template_kwargs = user
    edited_src = ns["grpo_trainer__tokenize_prompts"]("_tokenize_prompts", TRL_SOURCE)
    edited = _method(edited_src, ns)(trainer, CONVERSATIONS)[0]
    assert user == {"processor_kwargs": {"images_kwargs": {}}}
    assert all(gemma4_processor.tokenizer.pad_token_id not in x for x in edited)
    assert len(edited[0]) < len(edited[1])


def test_edit_is_registered_for_every_trainer_with_tokenize_prompts():
    """GRPO, RLOO and DistillationTrainer share TRL's `_tokenize_prompts`; each needs the edit and its helper."""
    tree = ast.parse(open(RL_REPLACEMENTS, encoding = "utf-8").read())
    registered = {}
    for node in tree.body:
        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)):
            continue
        call = node.value
        if not (isinstance(call.func, ast.Attribute) and call.func.attr == "append"):
            continue
        target = call.func.value
        if not (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)):
            continue
        arg = ast.unparse(call.args[0]) if call.args else ""
        if "grpo_trainer__tokenize_prompts" in arg or "_unsloth_prompt_no_padding_kwargs" in arg:
            registered.setdefault(ast.literal_eval(target.slice), set()).add(target.value.id)
    for trainer in ("grpo_trainer", "rloo_trainer", "distillation_trainer"):
        assert registered.get(trainer) == {"RL_FUNCTIONS", "RL_PRE_ITEMS"}, (trainer, registered)
