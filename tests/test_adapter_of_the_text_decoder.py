# SPDX-License-Identifier: AGPL-3.0-only
"""A LoRA of the text decoder alone (a CPU run, text_only = True) loaded into the full vision model by FastModel."""

import ast
import contextlib
import sys
import types
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")
if not hasattr(transformers, "Qwen3_5ForConditionalGeneration"):
    pytest.skip("needs a transformers with Qwen3.5", allow_module_level = True)

LOADER = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "loader.py"
IDS = torch.arange(5, 25)[None]


def _run_loader_block(**names):
    """The statements of FastModel.from_pretrained that prepare the names of a saved LoRA, on their own."""
    source = LOADER.read_text(encoding = "utf-8")
    block = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Try) and "adapter_layout_kwargs" in ast.unparse(node.body)
    ]
    assert len(block) == 1, "FastModel.from_pretrained does not map the names of a saved LoRA"
    names = dict(names, token = None, adapter_commit = None, local_files_only = True)
    exec(compile(ast.Module(body = block, type_ignores = []), str(LOADER), "exec"), names)
    return names


@pytest.fixture
def full_and_text():
    config = transformers.Qwen3_5Config(
        text_config = dict(
            vocab_size = 99,
            hidden_size = 32,
            intermediate_size = 48,
            num_hidden_layers = 2,
            num_attention_heads = 4,
            num_key_value_heads = 2,
            head_dim = 8,
            layer_types = ["full_attention"] * 2,
        ),
        vision_config = dict(
            depth = 1,
            hidden_size = 16,
            intermediate_size = 24,
            num_heads = 2,
            out_hidden_size = 32,
        ),
        tie_word_embeddings = False,
    )
    full = transformers.Qwen3_5ForConditionalGeneration(config).float().eval()
    text = transformers.Qwen3_5ForCausalLM(config.text_config).float().eval()
    text.load_state_dict(
        {
            k.replace("model.language_model.", "model."): v
            for k, v in full.state_dict().items()
            if "visual" not in k
        }
    )
    return full, text


def test_the_lora_of_the_text_decoder_works_in_the_full_model(full_and_text, tmp_path):
    zoo = pytest.importorskip("unsloth_zoo.peft_utils")
    if not hasattr(zoo, "adapter_layout_kwargs"):
        pytest.skip("needs the unsloth_zoo that maps the names")
    full, text = full_and_text
    config = peft.LoraConfig(
        r = 4, target_modules = ["q_proj", "down_proj"], init_lora_weights = False, task_type = "CAUSAL_LM"
    )
    trained = peft.get_peft_model(text, config).eval()
    trained.save_pretrained(tmp_path)
    names = _run_loader_block(model = full, old_model_name = str(tmp_path), peft_load_kwargs = {})
    with names["_report_unplaced"]:
        model = peft.PeftModel.from_pretrained(
            full, str(tmp_path), torch_device = "cpu", **names["peft_load_kwargs"]
        ).eval()
    with torch.no_grad():
        torch.testing.assert_close(
            model(input_ids = IDS).logits, trained(input_ids = IDS).logits, atol = 1e-5, rtol = 0
        )


def test_an_older_unsloth_zoo_still_loads(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "unsloth_zoo.peft_utils", types.ModuleType("old"))
    names = _run_loader_block(
        model = None,
        old_model_name = str(tmp_path),
        peft_load_kwargs = {},
        _report_unplaced = contextlib.nullcontext(),
    )
    assert names["peft_load_kwargs"] == {}
