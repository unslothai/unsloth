# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""block_swap_shaped refuses LoRA inits that rewrite or read base weights a load-time block swap moved to host."""

import ast, contextlib, os, types
import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UTILS = os.path.join(HERE, "unsloth", "models", "_utils.py")
NAMES = ("_block_swap_targets", "block_swap_shaped", "_block_swap_shaped_fallback")


def _ns():
    src = open(UTILS, encoding = "utf-8").read()
    tree = ast.parse(src)
    ns = {"contextlib": contextlib, "torch": torch}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "RESIDUAL_INIT_LORA_WEIGHTS" for t in node.targets
        ):
            exec(ast.get_source_segment(src, node), ns)
        if isinstance(node, ast.FunctionDef) and node.name in NAMES:
            exec(ast.get_source_segment(src, node), ns)
    assert "block_swap_shaped" in ns
    return ns


def _model(resident):
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size = 32,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 1,
    )
    model = LlamaForCausalLM(cfg)
    # Layer 1 is swapped; layer 0 stays on the card.
    block = types.SimpleNamespace(
        resident = resident, params = list(model.model.layers[1].parameters())
    )
    model._unsloth_block_swap = types.SimpleNamespace(blocks = [block], shaped = contextlib.nullcontext)
    return model


def _config(init, layers = None):
    # Set after construction: LoftQ / CorDA / LoRA-GA validate configs this check never reaches.
    config = peft.LoraConfig(r = 2, target_modules = ["q_proj"], layers_to_transform = layers)
    config.init_lora_weights = init
    return config


@pytest.mark.parametrize(
    "init", ["pissa", "pissa_niter_4", "olora", "corda", "loftq", "lora_ga", "astra"]
)
@pytest.mark.parametrize("resident", [True, False])
def test_base_rewriting_init_on_a_swapped_target_is_refused(init, resident):
    ns, model = _ns(), _model(resident)
    with pytest.raises(ValueError, match = "rewrites the base weights"):
        ns["block_swap_shaped"](model, init, lora_config = _config(init))
    with pytest.raises(ValueError, match = "rewrites the base weights"):
        ns["block_swap_shaped"](model, init, lora_config = _config(init), loading_adapter = True)


def test_init_targeting_only_unswapped_layers_is_allowed():
    ns, model = _ns(), _model(True)
    ns["block_swap_shaped"](model, "pissa", lora_config = _config("pissa", layers = [0]))
    ns["block_swap_shaped"](model, "mica", lora_config = _config("mica", layers = [0]))


def test_mica_reads_a_resident_block_but_not_an_evicted_one():
    ns = _ns()
    ns["block_swap_shaped"](_model(True), "mica", lora_config = _config("mica"))
    with pytest.raises(ValueError, match = "reads the base weights"):
        ns["block_swap_shaped"](_model(False), "mica", lora_config = _config("mica"))


@pytest.mark.parametrize("init", [True, False, "gaussian", "eva", "orthogonal"])
def test_inits_that_do_not_touch_the_base_are_unchanged(init):
    ns = _ns()
    ns["block_swap_shaped"](_model(False), init, lora_config = _config(init))


def test_no_swap_is_a_no_op():
    ns, model = _ns(), _model(False)
    model._unsloth_block_swap = None
    assert isinstance(
        ns["block_swap_shaped"](model, "pissa", lora_config = _config("pissa")),
        contextlib.nullcontext,
    )
