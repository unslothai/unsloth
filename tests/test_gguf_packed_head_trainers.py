# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""Only the SFT cross entropy scores a packed GGUF lm_head by vocabulary chunks. Every other generated trainer
(DPO, KTO, ORPO, GKD, GRPO, ...) decodes it once before TRL wraps the model, so its loss runs on a dense head as it
did before the head stayed packed: no full-logits fallback and no whole-head decode per `lm_head.weight` read."""

import textwrap

import pytest
import torch
from torch import nn

from unsloth.models import gguf_packed as gp
from unsloth.models import gguf_packed_head as gph
from unsloth.models import rl
from tests.test_gguf_packed_lora import _new_gguf_path, _write_llama_gguf

pytest.importorskip("unsloth_zoo.fused_losses.packed_head")

_PARAMS = {
    "dpo_trainer": ("model", "ref_model", "args"),
    "gkd_trainer": ("model", "teacher_model", "args"),
    "grpo_trainer": ("model", "reward_funcs", "args"),
}


@pytest.mark.parametrize("trainer_file", ["sft_trainer", "iterative_sft_trainer"])
def test_sft_trainers_keep_the_packed_head(trainer_file):
    assert rl._densify_packed_head_check(trainer_file, "SFTTrainer", ("model", "args")) == ""


@pytest.mark.parametrize(
    "trainer_file, models",
    [
        ("dpo_trainer", "model, ref_model"),
        ("gkd_trainer", "model, teacher_model"),
        ("grpo_trainer", "model"),
    ],
)
def test_other_trainers_decode_it_before_init(trainer_file, models):
    check = rl._densify_packed_head_check(trainer_file, "XTrainer", _PARAMS[trainer_file])
    assert f"_unsloth_densify_packed_heads({models}, reason = " in check
    compile(check, "<generated>", "exec")


@pytest.fixture
def packed(tmp_path, monkeypatch):
    from transformers import AutoModelForCausalLM

    _new_gguf_path()
    _write_llama_gguf(tmp_path / "tiny.gguf")
    monkeypatch.setenv("UNSLOTH_GGUF_PACKED_LM_HEAD", "1")
    with gp.gguf_packed_load():
        return AutoModelForCausalLM.from_pretrained(
            tmp_path,
            gguf_file = "tiny.gguf",
            dtype = torch.float32,
            attn_implementation = "eager",
            quantization_config = gp.gguf_packed_quantization_config(),
        )


def test_generated_check_decodes_the_head_the_preference_scorers_need(packed):
    from peft import LoraConfig, get_peft_model
    from unsloth.models.rl_replacements import _unsloth_gkd_dense_head

    head = packed.lm_head
    assert isinstance(head, gph.UnslothGGUFOutputHead)
    decoded = head.dequantize_weight(torch.float32)
    model = get_peft_model(packed, LoraConfig(r = 4, target_modules = ["q_proj", "v_proj"]))
    # The chunked DPO / KTO / ORPO / GKD scorers reject the packed head and fall back to full logits.
    assert _unsloth_gkd_dense_head(model.get_base_model()) is None
    ids = torch.randint(0, 512, (2, 7), generator = torch.Generator().manual_seed(0))
    with torch.no_grad():
        before = model(input_ids = ids).logits

    check = rl._densify_packed_head_check("dpo_trainer", "DPOTrainer", _PARAMS["dpo_trainer"])
    scope = {"model": model, "ref_model": None}
    exec(
        compile(
            "def init(model, ref_model):\n" + textwrap.indent(check, "    "), "<generated>", "exec"
        ),
        scope,
    )
    scope["init"](model, None)

    head = model.get_output_embeddings()
    assert (
        type(head) is nn.Linear and head is packed.lm_head
    )  # same object: references the trainer holds stay valid
    assert torch.equal(head.weight, decoded) and not head.weight.requires_grad
    assert _unsloth_gkd_dense_head(model.get_base_model()) is head
    with torch.no_grad():
        torch.testing.assert_close(model(input_ids = ids).logits, before, rtol = 1e-5, atol = 1e-5)
    assert gph.densify_packed_output_heads(model) == 0  # idempotent
