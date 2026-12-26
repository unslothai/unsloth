# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Text-only GLM-5.3-Flash trains with the fused loss: no logits of every token over the 151,552 word vocabulary."""

import importlib.metadata
import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("transformers.models.glm5_next.modeling_glm5_next")


def _script():
    """In a process of its own: the compiler swaps the model classes for all that follows."""
    import unsloth  # noqa: F401
    import torch
    from transformers import AutoModelForCausalLM
    from unsloth_zoo.compiler import unsloth_compile_transformers
    from unsloth_zoo.hf_utils import get_transformers_model_type

    from test_gguf_packed_glm5_next import _config

    from unsloth.models._utils import _mark_unsloth_model
    from unsloth.models.gguf_packed_archs import glm5_next_causal_lm
    from unsloth.models.loader import _sync_registered_auto_classes

    glm5_next_causal_lm()
    config = _config()
    torch.manual_seed(0)
    stock = AutoModelForCausalLM.from_config(config, dtype = torch.float32).train()
    state = {k: v.clone() for k, v in stock.state_dict().items()}
    ids = torch.randint(0, config.vocab_size, (2, 24), generator = torch.Generator().manual_seed(7))
    labels = ids.clone()
    labels[:, :9] = -100

    def step(model, labels = labels):
        shapes = []
        hook = model.lm_head.register_forward_hook(lambda m, a, out: shapes.append(list(out.shape)))
        model.zero_grad(set_to_none = True)
        out = model(input_ids = ids, labels = labels, num_items_in_batch = torch.tensor(28))
        out.loss.backward()
        hook.remove()
        return (
            out.loss.item(),
            {n: p.grad for n, p in model.named_parameters() if p.grad is not None},
            shapes,
        )

    want, want_grads, stock_shapes = step(stock)
    model_types = get_transformers_model_type(config)
    for model_type in model_types:
        unsloth_compile_transformers(model_type)
    _sync_registered_auto_classes(AutoModelForCausalLM)
    model = AutoModelForCausalLM.from_config(config, dtype = torch.float32).train()
    model.load_state_dict(state)
    _mark_unsloth_model(model)
    got, grads, shapes = step(model)
    result = {
        "sizes": [config.vocab_size, config.hidden_size],
        "compiled": type(model) is not type(stock),
        "loss": [want, got],
        "stock_head": stock_shapes,
        "head": shapes,
        "same_grads": grads.keys() == want_grads.keys(),
        # Against the largest one: some gradients here are 1e-6, all rounding.
        "grad_error": (
            max((grads[n] - g).norm() for n, g in want_grads.items())
            / max(g.norm() for g in want_grads.values())
        ).item(),
    }
    with torch.no_grad():
        result["answer"] = list(model.eval()(input_ids = ids, logits_to_keep = 1).logits.shape)
        os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "1"
        result["hidden"] = list(model(input_ids = ids, logits_to_keep = 5).logits.shape)
        del os.environ["UNSLOTH_RETURN_HIDDEN_STATES"]

    print("RESULT" + json.dumps(result))


def test_the_fused_loss_is_used_and_equals_the_loss_of_the_logits(tmp_path):
    try:
        importlib.metadata.version("triton")  # conftest.py may have put a stand-in into sys.modules
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("the GPU loader needs triton")
    env = dict(
        os.environ,
        UNSLOTH_COMPILE_LOCATION = str(tmp_path / "compiled"),
        UNSLOTH_DISABLE_STATISTICS = "1",
        PYTHONPATH = os.pathsep.join(p for p in sys.path if p),
    )
    env.pop(
        "UNSLOTH_DISABLE_CPU_FALLBACK", None
    )  # conftest.py sets it; this process has no spoofed GPU
    done = subprocess.run(
        [sys.executable, os.path.abspath(__file__)],
        env = env,
        cwd = tmp_path,
        capture_output = True,
        text = True,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    got = json.loads(done.stdout.split("RESULT")[1].splitlines()[0])
    vocab, hidden = got["sizes"]
    assert got["compiled"] and got["stock_head"] == [[2, 24, vocab]]
    assert got["head"] == [], "the logits of every token were built"
    assert got["loss"][1] == pytest.approx(got["loss"][0], rel = 1e-5)
    assert got["same_grads"] and got["grad_error"] < 1e-5
    assert got["answer"] == [2, 1, vocab]
    assert got["hidden"] == [2, 5, hidden]


if __name__ == "__main__":
    _script()
