# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Rows are rendered before the model loads: that first tokenizer needs the repairs of Unsloth's loaders."""

import queue
import sys

import pytest
from datasets import Dataset

tokenizers = pytest.importorskip("tokenizers")
transformers = pytest.importorskip("transformers")

from utils.datasets import format_and_template_dataset  # noqa: E402

# The condition of the Hub file: an empty think block before the last answer.
_QWEN3_INSTRUCT = (
    "{%- for message in messages %}{{- '<|im_start|>' + message.role + '\\n' }}"
    "{%- set reasoning_content = message.reasoning_content or '' %}"
    "{%- if message.role == 'assistant' %}"
    "{%- if loop.last or (not loop.last and reasoning_content) %}"
    "{{- '<think>\\n' + reasoning_content + '\\n</think>\\n\\n' }}{%- endif %}{%- endif %}"
    "{{- message.content + '<|im_end|>\\n' }}{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
)
_ALPACA = {"instruction": "Capital of France?", "input": "", "output": "Paris."}
_CHAT = {
    "messages": [
        {"role": "user", "content": "Capital of France?"},
        {"role": "assistant", "content": "Paris."},
    ]
}
_TEXT = "<|im_start|>user\nCapital of France?<|im_end|>\n<|im_start|>assistant\nParis.<|im_end|>\n"


def _saved_tokenizer(folder):
    words = {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2, "Paris": 3, "a": 4}
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(words, unk_token = "<|endoftext|>"))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object = backend,
        eos_token = "<|im_end|>",
        pad_token = "<|endoftext|>",
        chat_template = _QWEN3_INSTRUCT,
    )
    tokenizer.save_pretrained(folder)
    return str(folder)


def _preview_text(monkeypatch, source, row):
    from core.training import token_preview_worker

    # The worker normally owns its process; here its process-wide guards stay off.
    for guard in (
        "utils.security.hub_data_files.install",
        "utils.security.dataset_media.install",
        "utils.security.dataset_media.restore_after_unsloth_import",
        "utils.transformers_version.activate_transformers_for_subprocess",
        "utils.transformers_backports.install",
        "core.training.token_preview_worker._skip_fingerprint_hashing",
    ):
        monkeypatch.setattr(guard, lambda *a, **kw: None)
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.setenv("PYTHONWARNINGS", "ignore")
    requests, replies = queue.Queue(), queue.Queue()
    requests.put({"id": 1, "rows": [row], "format_type": "auto", "max_seq_length": 128})
    requests.put({"op": "shutdown"})
    token_preview_worker.run_token_preview_process(
        cmd_queue = requests, resp_queue = replies, config = {"model_name": source}
    )
    reply = replies.get(timeout = 1)

    assert reply["ok"], reply.get("error")
    return reply["result"]["samples"][0]["text"]


@pytest.mark.parametrize("row", [_ALPACA, _CHAT], ids = ["alpaca", "chat"])
def test_training_rows_and_preview_use_the_repaired_template(tmp_path, monkeypatch, row):
    pytest.importorskip("unsloth_zoo.dataset_utils")
    pytest.importorskip("unsloth.tokenizer_utils")
    import core.training.trainer as trainer_mod

    if not hasattr(trainer_mod.UnslothTrainer, "pre_detect_and_load_tokenizer"):
        pytest.skip("A Mac loads the tokenizer with the model")
    source = _saved_tokenizer(tmp_path / "Qwen3-4B-Instruct-2507")
    monkeypatch.setattr(trainer_mod, "detect_audio_type_checked", lambda *a, **kw: (None, True))
    monkeypatch.setattr(trainer_mod, "is_vision_model", lambda *a, **kw: False)
    trainer = trainer_mod.UnslothTrainer()
    trainer.pre_detect_and_load_tokenizer(source)
    result = format_and_template_dataset(
        Dataset.from_list([row]),
        model_name = source,
        tokenizer = trainer.tokenizer,
        prefer_native_alpaca = True,
        num_proc = 1,
    )

    assert result["dataset"]["text"] == [_TEXT]

    assert _preview_text(monkeypatch, source, row) == _TEXT


@pytest.mark.parametrize("named", ["tokenizer", "processor"])
def test_a_mac_repairs_the_template_without_trl(monkeypatch, named):
    from types import SimpleNamespace

    from utils.datasets import chat_templates

    monkeypatch.setattr(chat_templates, "_is_mlx_runtime", lambda: True)
    monkeypatch.setitem(sys.modules, "unsloth.tokenizer_utils", None)
    inner = SimpleNamespace(chat_template = _QWEN3_INSTRUCT)
    tokenizer = SimpleNamespace(chat_template = _QWEN3_INSTRUCT, tokenizer = inner)
    # A processor has no name of its own.
    owner = inner if named == "processor" else tokenizer
    owner.name_or_path = "/hub/models--unsloth--Qwen3-4B-Instruct-2507/snapshots/1"

    assert chat_templates.with_loader_repairs(tokenizer) is tokenizer
    assert "loop.last" not in tokenizer.chat_template
    assert inner.chat_template == tokenizer.chat_template


def test_the_preview_on_a_mac_without_torch_uses_the_repaired_template(tmp_path, monkeypatch):
    from utils.datasets import chat_templates

    monkeypatch.setattr(chat_templates, "_is_mlx_runtime", lambda: True)
    for name in ("unsloth.tokenizer_utils", "unsloth.chat_templates", "unsloth_zoo.dataset_utils"):
        monkeypatch.setitem(sys.modules, name, None)
    source = _saved_tokenizer(tmp_path / "Qwen3-4B-Instruct-2507")

    assert _preview_text(monkeypatch, source, _CHAT) == _TEXT


@pytest.mark.parametrize("mac", [False, True])
def test_a_lora_on_the_tokenizer_of_its_base_is_rendered_as_it_learned(tmp_path, monkeypatch, mac):
    from types import SimpleNamespace

    from utils.datasets import chat_templates

    if not mac:
        pytest.importorskip("unsloth_zoo")
        pytest.importorskip("unsloth.tokenizer_utils")
    monkeypatch.setattr(chat_templates, "_is_mlx_runtime", lambda: mac)
    learned = "{%- if (clear_thinking is defined and not clear_thinking) %}x{%- endif %}"
    (tmp_path / "adapter_config.json").write_text("{}")
    for loaded, kept in ((str(tmp_path), True), ("unsloth/GLM-5.3-Flash", False)):
        tokenizer = SimpleNamespace(chat_template = learned, name_or_path = "unsloth/GLM-5.3-Flash")
        chat_templates.with_loader_repairs(tokenizer, loaded)
        assert (tokenizer.chat_template == learned) == kept


def test_the_trainer_tells_the_repairs_what_it_loads(tmp_path, monkeypatch):
    pytest.importorskip("unsloth_zoo")
    pytest.importorskip("unsloth.tokenizer_utils")
    import core.training.trainer as trainer_mod

    if not hasattr(trainer_mod.UnslothTrainer, "pre_detect_and_load_tokenizer"):
        pytest.skip("A Mac loads the tokenizer with the model")
    source, seen = _saved_tokenizer(tmp_path / "my-lora"), []
    monkeypatch.setattr(trainer_mod, "detect_audio_type_checked", lambda *a, **kw: (None, True))
    monkeypatch.setattr(trainer_mod, "is_vision_model", lambda *a, **kw: False)
    monkeypatch.setattr(
        trainer_mod, "with_loader_repairs", lambda tok, loaded = None: seen.append(loaded) or tok
    )
    trainer_mod.UnslothTrainer().pre_detect_and_load_tokenizer(source)
    assert seen == [source]
