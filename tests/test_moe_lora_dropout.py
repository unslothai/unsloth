# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""lora_dropout != 0 with fused MoE expert LoRA (PEFT target_parameters).

PEFT's ParamWrapper refuses any nonzero lora_dropout, and get_peft_model auto-adds expert LoRA on MoE models, so
lora_dropout = 0.05 crashed there. Such adapters now train with lora_dropout = 0. CPU only: a tiny random Qwen3-MoE built from a config, no download.
"""

import ast
import importlib.util
import pathlib

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from peft import LoraConfig, PeftModel, get_peft_model  # noqa: E402

try:
    from peft.tuners.lora.layer import ParamWrapper
except ImportError:  # PEFT without target_parameters
    pytest.skip("PEFT has no target_parameters support", allow_module_level = True)

try:
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
except ImportError:
    pytest.skip("transformers has no Qwen3-MoE", allow_module_level = True)

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODELS = ROOT / "unsloth" / "models"

# Loaded by path: `import unsloth` needs an accelerator, this module needs only torch and PEFT.
_spec = importlib.util.spec_from_file_location("_moe_lora_dropout", MODELS / "_moe_lora_dropout.py")
moe_dropout = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(moe_dropout)

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]
TARGET_PARAMETERS = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
P = 0.05


def _tiny_moe():
    torch.manual_seed(0)
    config = Qwen3MoeConfig(
        hidden_size = 64,
        intermediate_size = 128,
        moe_intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 16,
        num_experts = 4,
        num_experts_per_tok = 2,
        vocab_size = 128,
        max_position_embeddings = 128,
    )
    model = Qwen3MoeForCausalLM(config)
    names = {name for name, _ in model.named_parameters()}
    if not any(name.endswith("mlp.experts.gate_up_proj") for name in names):
        pytest.skip("this transformers keeps Qwen3-MoE experts unfused (no target_parameters)")
    return model


def _config(lora_dropout, target_parameters = TARGET_PARAMETERS):
    return LoraConfig(
        r = 4,
        lora_alpha = 8,
        target_modules = TARGET_MODULES,
        target_parameters = target_parameters,
        lora_dropout = lora_dropout,
        task_type = "CAUSAL_LM",
    )


def _unsloth_way(lora_dropout, target_parameters = TARGET_PARAMETERS):
    """What FastModel / FastLanguageModel.get_peft_model now do before PEFT's get_peft_model."""
    config = _config(
        moe_dropout.lora_config_dropout(lora_dropout, target_parameters), target_parameters
    )
    return get_peft_model(_tiny_moe(), config)


def _ids():
    return torch.randint(0, 128, (2, 16), generator = torch.Generator().manual_seed(1))


def test_main_behaviour_raises():
    """origin/main passed the caller's lora_dropout straight to LoraConfig: PEFT refuses it."""
    with pytest.raises(ValueError, match = "does not work with lora_dropout != 0"):
        get_peft_model(_tiny_moe(), _config(P))


def test_fix_builds_with_dropout_off(capsys):
    model = _unsloth_way(P)
    assert "training with lora_dropout = 0" in capsys.readouterr().out
    assert model.peft_config["default"].lora_dropout == 0
    assert any(isinstance(m, ParamWrapper) for m in model.modules()), "experts lost their LoRA"
    lora_layers = [
        m for m in model.modules() if hasattr(m, "lora_dropout") and "default" in m.lora_dropout
    ]
    assert lora_layers
    assert all(isinstance(m.lora_dropout["default"], torch.nn.Identity) for m in lora_layers)
    assert not any(isinstance(m, torch.nn.Dropout) and m.p > 0 for m in model.modules())


def test_training_step_and_plain_peft_round_trip(tmp_path):
    model = _unsloth_way(P)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    expert_lora = [
        p for n, p in model.named_parameters() if p.requires_grad and "experts" in n and "lora" in n
    ]
    assert expert_lora, "no trainable expert LoRA"
    before = [p.detach().clone() for p in expert_lora]
    optimizer = torch.optim.AdamW(trainable, lr = 1e-2)
    ids = _ids()
    losses = []
    for _ in range(5):
        loss = model(input_ids = ids, labels = ids).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        losses.append(float(loss))
    assert all(torch.isfinite(torch.tensor(losses)))
    assert losses[-1] < losses[0]
    assert any(not torch.equal(a, p) for a, p in zip(before, expert_lora)), "experts did not train"

    model.save_pretrained(tmp_path)
    import json

    saved = json.loads((tmp_path / "adapter_config.json").read_text())
    assert saved["lora_dropout"] == 0
    assert set(saved["target_parameters"]) == set(TARGET_PARAMETERS)

    model.eval()
    with torch.no_grad():
        expected = model(input_ids = ids).logits
    torch.manual_seed(0)
    # torch_device: under the CPU suites' CUDA spoof PEFT would otherwise pick "cuda" for the adapter.
    reloaded = PeftModel.from_pretrained(
        _tiny_moe(), tmp_path, torch_device = "cpu"
    )  # plain PEFT, no Unsloth
    reloaded.eval()
    with torch.no_grad():
        torch.testing.assert_close(reloaded(input_ids = ids).logits, expected)
        merged = reloaded.merge_and_unload()
        torch.testing.assert_close(merged(input_ids = ids).logits, expected, atol = 1e-4, rtol = 1e-4)


def _structure(model):
    return [(name, type(module).__name__, repr(module)) for name, module in model.named_modules()]


@pytest.mark.parametrize("target_parameters", [TARGET_PARAMETERS, None])
def test_zero_dropout_is_unchanged(capsys, target_parameters):
    """lora_dropout = 0 (and non-MoE targets) build exactly what origin/main built."""
    assert moe_dropout.lora_config_dropout(0.0, target_parameters) == 0.0
    torch.manual_seed(0)
    main = get_peft_model(_tiny_moe(), _config(0.0, target_parameters))
    torch.manual_seed(0)
    fixed = _unsloth_way(0.0, target_parameters)
    assert capsys.readouterr().out == ""
    assert main.peft_config["default"].to_dict() == fixed.peft_config["default"].to_dict()
    assert _structure(main) == _structure(fixed)
    for (name_a, a), (name_b, b) in zip(main.state_dict().items(), fixed.state_dict().items()):
        assert name_a == name_b and torch.equal(a, b)


def test_non_moe_dropout_untouched(capsys):
    """No target_parameters: lora_dropout goes to LoraConfig as before."""
    assert moe_dropout.lora_config_dropout(P, None) == P
    assert moe_dropout.lora_config_dropout(P, []) == P
    assert capsys.readouterr().out == ""


def _calls_after(tree, first, then):
    """Line numbers of `then(...)` calls that follow a `first(...)` call in the same function."""
    found = []
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef) or function.name != "get_peft_model":
            continue
        calls = [
            (node.lineno, node.func.id)
            for node in ast.walk(function)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        ]
        first_lines = [line for line, name in calls if name == first]
        found += [
            line for line, name in calls if name == then and first_lines and line > min(first_lines)
        ]
    return found


@pytest.mark.parametrize("source", ["llama.py", "vision.py"])
def test_both_get_peft_model_paths_wired(source):
    tree = ast.parse((MODELS / source).read_text())
    assert _calls_after(tree, "lora_config_dropout", "LoraConfig")
    assert _calls_after(tree, "lora_config_dropout", "_get_peft_model")
