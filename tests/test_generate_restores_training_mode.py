# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import ast, functools, os, types

import pytest
import torch

VISION = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "unsloth", "models", "vision.py"
)
SRC = open(VISION, encoding = "utf-8").read()


def _lift(
    for_training,
    eval_state = lambda model: None,
    eval_restore = None,
):
    node = next(
        n
        for n in ast.parse(SRC).body
        if isinstance(n, ast.FunctionDef) and n.name == "_generate_restoring_training_mode"
    )
    ns = {
        "functools": functools,
        "FastBaseModel": types.SimpleNamespace(for_training = for_training),
        "generation_checkpointing_mode": _lift_mode(),
        # The full for_training path; the targeted eval restore has its own tests below.
        "eval_generate_state": eval_state,
        "restore_eval_generate_state": eval_restore,
        "keep_gguf_int8_codes": _keep_codes,
        "_generic_decode_graphs": types.SimpleNamespace(_ATTR = "_unsloth_generic_decode_graphs"),
        "_release_decode_graphs_on_train": lambda model: _DEFERRED.append(model),
        # No fp8 / int8 LoRA bases here (tests/test_int8_lora_nf4_lifecycle.py covers them).
        "fp8_lora_attached": lambda model: False,
        "reattach_fp8_lora_on_train": lambda model: None,
    }
    exec(compile(ast.Module(body = [node], type_ignores = []), VISION, "exec"), ns)
    return ns["_generate_restoring_training_mode"]


import contextlib

_KEPT = []
_DEFERRED = []


@contextlib.contextmanager
def _keep_codes(keep = True):
    _KEPT.append(keep)
    yield


_MODE = {}


def _lift_mode():
    if "fn" not in _MODE:
        utils = os.path.join(os.path.dirname(VISION), "_utils.py")
        node = next(
            n
            for n in ast.parse(open(utils, encoding = "utf-8").read()).body
            if isinstance(n, ast.FunctionDef) and n.name == "generation_checkpointing_mode"
        )
        ns = {}
        exec(compile(ast.Module(body = [node], type_ignores = []), utils, "exec"), ns)
        _MODE["fn"] = ns["generation_checkpointing_mode"]
    return _MODE["fn"]


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gradient_checkpointing = False
        self.linear = torch.nn.Linear(2, 2)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([_Layer(), _Layer()])


def _for_inference(model):
    for m in model.modules():
        m.training = False
        if hasattr(m, "gradient_checkpointing"):
            m.gradient_checkpointing = False


def _for_training(calls):
    def for_training(model, use_gradient_checkpointing = None):
        calls.append(use_gradient_checkpointing)
        for m in model.modules():
            m.training = True
            if hasattr(m, "gradient_checkpointing"):
                m.gradient_checkpointing = use_gradient_checkpointing

    return for_training


def _state(model):
    return (
        [m.training for m in model.modules()],
        [m.gradient_checkpointing for m in model.modules() if hasattr(m, "gradient_checkpointing")],
    )


@pytest.mark.parametrize("mode", ["unsloth", True])
def test_generate_during_training_hands_back_the_training_state(mode):
    calls = []
    wrapped = _lift(_for_training(calls))

    def generate(self, *args, **kwargs):
        _for_inference(self)
        return "tokens"

    model = _Model().train()
    for layer in model.layers:
        layer.gradient_checkpointing = mode
    before = _state(model)
    assert wrapped(generate)(model, input_ids = None) == "tokens"
    assert calls == [mode]
    assert _state(model) == before


def test_a_generate_that_raises_still_hands_back_the_training_state():
    calls = []
    wrapped = _lift(_for_training(calls))

    def generate(self, *args, **kwargs):
        _for_inference(self)
        raise RuntimeError("generation failed")

    model = _Model().train()
    for layer in model.layers:
        layer.gradient_checkpointing = True
    before = _state(model)
    with pytest.raises(RuntimeError):
        wrapped(generate)(model)
    assert calls == [True] and _state(model) == before


def test_generate_outside_training_is_left_alone():
    calls = []
    wrapped = _lift(_for_training(calls))
    model = _Model().eval()

    def generate(self, *args, **kwargs):
        _for_inference(self)
        return "tokens"

    assert wrapped(generate)(model) == "tokens"
    assert calls == []
    assert wrapped(generate).__name__ == "generate"


def test_the_installed_generate_is_the_restoring_one():
    tree = ast.parse(SRC)
    installs = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Attribute) and t.attr == "generate" for t in n.targets)
        and "unsloth_base_fast_generate" in ast.unparse(n.value)
    ]
    assert installs and all(
        "_generate_restoring_training_mode" in ast.unparse(n.value) for n in installs
    )


def test_real_for_inference_then_for_training_round_trip():
    try:
        from unsloth.models.vision import FastBaseModel, _generate_restoring_training_mode
        from transformers import LlamaConfig, LlamaForCausalLM
    except Exception as e:
        pytest.skip(reason = f"needs an importable unsloth (GPU stack or CPU backend): {e}")
    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    model = LlamaForCausalLM(config)
    model.gradient_checkpointing_enable()
    model.train()

    def state():
        return (
            all(m.training for m in model.modules()),
            sorted(
                {
                    repr(m.gradient_checkpointing)
                    for m in model.modules()
                    if hasattr(m, "gradient_checkpointing")
                }
            ),
        )

    before = state()
    assert before == (True, ["True"])

    def generate(self, *args, **kwargs):
        FastBaseModel.for_inference(self)
        return "tokens"

    generate(model)
    assert state() == (False, ["False"])
    model.gradient_checkpointing_enable()
    model.train()
    assert _generate_restoring_training_mode(generate)(model) == "tokens"
    assert state() == before


def test_eval_then_generate_then_train_keeps_checkpointing():
    """An eval callback: model.eval(), generate(), then the trainer's model.train(). Checkpointing and use_cache come
    back after generate, while the modules stay in eval mode until the trainer flips them."""
    calls = []
    wrapped = _lift(_for_training(calls))

    def generate(self, *args, **kwargs):
        _for_inference(self)
        return "tokens"

    model = _Model().train()
    for layer in model.layers:
        layer.gradient_checkpointing = "unsloth"
    model.eval()
    assert wrapped(generate)(model) == "tokens"
    assert calls == ["unsloth"]
    training, checkpointing = _state(model)
    assert not any(training)  # still in eval, as the callback left it
    assert checkpointing == ["unsloth", "unsloth"]
    model.train()  # what the trainer's next training_step does
    assert _state(model) == ([True] * len(training), ["unsloth", "unsloth"])


def test_eval_generate_without_checkpointing_is_left_alone():
    calls = []
    wrapped = _lift(_for_training(calls))
    model = _Model().eval()  # no layer checkpoints

    def generate(self, *args, **kwargs):
        _for_inference(self)
        return "tokens"

    assert wrapped(generate)(model) == "tokens"
    assert calls == []


def test_llama_generate_restores_checkpointing_after_an_eval_mode_generate():
    llama = os.path.join(os.path.dirname(VISION), "llama.py")
    tree = ast.parse(open(llama, encoding = "utf-8").read())
    fn = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "unsloth_fast_generate"
    )
    src = ast.unparse(fn)
    assert "eval_modes" in src
    assert "if restore_training_mode or eval_modes is not None:" in src


def test_real_eval_then_generate_then_train_round_trip():
    try:
        from unsloth.models.vision import FastBaseModel, _generate_restoring_training_mode
        from transformers import LlamaConfig, LlamaForCausalLM
    except Exception as e:
        pytest.skip(f"unsloth not importable: {e}")
    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    model = LlamaForCausalLM(config)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()

    def generate(self, *args, **kwargs):
        FastBaseModel.for_inference(self)
        return "tokens"

    def checkpointing():
        return sorted(
            {
                repr(m.gradient_checkpointing)
                for m in model.modules()
                if hasattr(m, "gradient_checkpointing")
            }
        )

    model.eval()
    assert _generate_restoring_training_mode(generate)(model) == "tokens"
    assert not any(m.training for m in model.modules())
    model.train()
    assert all(m.training for m in model.modules())
    assert checkpointing() == ["True"] and model.config.use_cache is False


def test_pure_inference_generate_does_not_walk_the_modules(monkeypatch):
    """Chat loops and eval sweeps call generate() many times: once the flag holders are known, a model without
    checkpointing is answered from them, with no walk over every module."""
    calls = []
    wrapped = _lift(_for_training(calls))
    model = _Model().eval()
    mode = _lift_mode()
    assert mode(model) is False  # what installing generate does once
    walks = []
    real_modules, real_named = torch.nn.Module.modules, torch.nn.Module.named_modules

    def counted_modules(self):
        walks.append(self)
        return real_modules(self)

    def counted_named(self, *args, **kwargs):
        walks.append(self)
        return real_named(self, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "modules", counted_modules)
    monkeypatch.setattr(torch.nn.Module, "named_modules", counted_named)

    def generate(self, *args, **kwargs):
        return "tokens"

    for _ in range(3):
        assert wrapped(generate)(model) == "tokens"
    assert walks == [] and calls == []


def test_a_training_model_confirms_no_checkpointing_on_every_module():
    """The cached holders said no checkpointing but a module gained the flag since: a training generate walks again
    rather than hand back the wrong mode."""
    calls = []
    wrapped = _lift(_for_training(calls))
    model = _Model().train()
    mode = _lift_mode()
    assert mode(model) is False
    model.extra = _Layer()
    model.extra.gradient_checkpointing = True

    def generate(self, *args, **kwargs):
        return "tokens"

    assert wrapped(generate)(model) == "tokens"
    assert calls == [True]


def test_a_block_swapped_after_priming_is_read_not_the_detached_one():
    """Offload or a user replacing a decoder block after the holders were cached: the new block's flag counts, the
    detached block's does not."""
    mode = _lift_mode()
    model = _Model()
    assert mode(model) is False
    replacement = _Layer()
    replacement.gradient_checkpointing = "unsloth"
    model.layers[1] = replacement
    assert mode(model) == "unsloth"
    detached = model.layers[0]
    model.layers[0] = _Layer()
    detached.gradient_checkpointing = True  # a module no longer in the model must not count
    model.layers[1].gradient_checkpointing = False
    assert mode(model) is False


def test_a_replaced_container_is_noticed():
    """A container above the flag holders swapped (a wrapper rebuilt the layer list): the cached paths lead to other
    modules now, so the holders are found again."""
    mode = _lift_mode()
    model = _Model()
    assert mode(model) is False
    fresh = torch.nn.ModuleList([_Layer(), _Layer()])
    fresh[0].gradient_checkpointing = True
    model.layers = fresh
    assert mode(model) is True


def test_unrelated_module_changes_keep_the_cache(monkeypatch):
    """Adapters injected next to the holders (get_peft_model, or a decode step that sets submodules) leave the holder
    paths intact: no walk."""
    mode = _lift_mode()
    model = _Model()
    assert mode(model) is False
    model.layers[0].linear.lora = torch.nn.Linear(2, 2)
    walks = []
    real = torch.nn.Module.named_modules

    def counted(self, *args, **kwargs):
        walks.append(self)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "named_modules", counted)
    assert mode(model) is False
    assert walks == []


def test_the_cache_lives_on_the_model_generate_is_bound_to():
    mode = _lift_mode()
    inner = _Model()
    outer = torch.nn.Module()
    outer.model = inner  # a wrapper (PEFT) around the model generate() is bound to
    mode(inner)
    assert "_unsloth_checkpointing_holders" in inner.__dict__
    assert "_unsloth_checkpointing_holders" not in outer.__dict__
    src = ast.unparse(
        next(
            n
            for n in ast.walk(ast.parse(SRC))
            if isinstance(n, ast.FunctionDef) and n.name == "restoring"
        )
    )
    assert "generation_checkpointing_mode(self)" in src  # self: the bound model


def test_eval_generate_restores_only_what_training_needs():
    """With a cheap state available, an eval-mode generate puts back that state (no full for_training, which costs an
    eval-callback generate loop about 25 ms a call) and keeps the GGUF int8 codes through the generate."""
    calls, restored = [], []
    wrapped = _lift(
        _for_training(calls),
        eval_state = lambda model: "state",
        eval_restore = lambda model, state, release_decode = True: restored.append(
            (state, release_decode)
        ),
    )
    model = _Model().train()
    for layer in model.layers:
        layer.gradient_checkpointing = "unsloth"
    model.eval()
    _KEPT.clear()

    def generate(self, *args, **kwargs):
        return "tokens"

    assert wrapped(generate)(model) == "tokens"
    assert calls == [] and restored == [("state", False)] and _KEPT == [True]
    # Kept decode graphs on the model: they make way for training at its next train(), not after this generate.
    _DEFERRED.clear()
    model.__dict__["_unsloth_generic_decode_graphs"] = object()
    restored.clear()
    assert wrapped(generate)(model) == "tokens"
    assert restored == [("state", False)] and _DEFERRED == [model]


def test_kept_decode_graphs_are_released_at_the_next_train_only(monkeypatch):
    """An eval loop keeps its decode graphs between generates; the trainer's model.train() frees them once."""
    try:
        import unsloth.models.vision as vision
    except Exception as e:
        pytest.skip(f"unsloth not importable: {e}")
    released = []
    monkeypatch.setattr(
        vision._decode_graphs,
        "release_for_training",
        lambda model, force = False: released.append(model),
    )

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(2, 2)

    model, other = Tiny(), Tiny()
    vision._release_decode_graphs_on_train(model)
    model.eval()  # train(False): nothing yet
    other.train()  # another model: nothing
    assert released == []
    model.train()
    model.train()
    assert released == [model]  # once
    assert all(m.training for m in model.modules())


def test_real_eval_generate_state_round_trip():
    """The real eval_generate_state / restore_eval_generate_state around the real FastBaseModel.for_inference on a
    tiny Llama: checkpointing on, use_cache off, no generation flag, the tokenizer's padding side back, eval kept."""
    try:
        from unsloth.models.vision import FastBaseModel
        from unsloth.models._utils import eval_generate_state, restore_eval_generate_state
        from transformers import LlamaConfig, LlamaForCausalLM
        from unsloth_zoo.training_utils import disable_use_cache
    except Exception as e:
        pytest.skip(f"unsloth not importable: {e}")
    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    model = LlamaForCausalLM(config)
    model.gradient_checkpointing_enable()
    disable_use_cache(model)
    model._saved_temp_tokenizer = types.SimpleNamespace(padding_side = "right")
    model.eval()
    state = eval_generate_state(model)
    assert state is not None
    FastBaseModel.for_inference(model)
    assert model.config.use_cache is True and "_flag_for_generation" in model.__dict__
    restore_eval_generate_state(model, state)
    flags = {
        repr(m.gradient_checkpointing)
        for m in model.modules()
        if hasattr(m, "gradient_checkpointing")
    }
    assert flags == {"True"}
    assert model.config.use_cache is False
    assert "_flag_for_generation" not in model.__dict__
    assert model._saved_temp_tokenizer.padding_side == "right"
    assert not any(m.training for m in model.modules())


def test_parallel_or_fp8_models_take_the_full_restore():
    try:
        import unsloth.models._utils as utils
    except Exception as e:
        pytest.skip(f"unsloth not importable: {e}")
    model = _Model().eval()
    model.__dict__["_unsloth_fp8_lora_bases"] = (object(),)
    assert utils.eval_generate_state(model) is None


def test_llama_eval_generate_keeps_held_decode_graphs():
    """The FastLlamaModel path keeps an eval-mode generate's decode graphs (HELD) for the loop's next generate, as
    before the eval restore existed; the training forward's release_if_training frees them when training resumes."""
    llama = open(os.path.join(os.path.dirname(VISION), "llama.py"), encoding = "utf-8").read()
    assert "restore_eval_generate_state(self, eval_state, release_decode = False)" in llama
    assert "restore_eval_generate_state(self, eval_state)\n" not in llama
    assert "_decode_graphs.release_if_training(self)" in llama


def test_real_eval_generate_state_keeps_mixed_module_modes():
    """A child left in training mode under an eval root (dropout on for sampling) is in training mode again after
    the targeted restore, as the full restore's mode snapshot left it."""
    try:
        from unsloth.models.vision import FastBaseModel
        from unsloth.models._utils import eval_generate_state, restore_eval_generate_state
        from transformers import LlamaConfig, LlamaForCausalLM
    except Exception as e:
        pytest.skip(f"unsloth not importable: {e}")
    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    model = LlamaForCausalLM(config)
    model.gradient_checkpointing_enable()
    model.eval()
    model.model.layers[0].train()
    before = {name: m.training for name, m in model.named_modules()}
    state = eval_generate_state(model)
    FastBaseModel.for_inference(model)
    assert not any(m.training for m in model.modules())
    restore_eval_generate_state(model, state, release_decode = False)
    assert {name: m.training for name, m in model.named_modules()} == before


def test_eval_generate_state_offloads_gguf_packed_blocks_again(monkeypatch):
    """A GGUF int8 model: for_inference under keep_gguf_int8_codes brings the offloaded packed blocks back beside the
    codes; the targeted restore runs prepare_gguf_int8, which offloads them again, as for_training did."""
    try:
        import unsloth.models._utils as utils
        import unsloth.models.gguf_packed as gguf_packed
    except Exception as e:
        pytest.skip(f"unsloth not importable: {e}")
    prepared = []
    monkeypatch.setattr(gguf_packed, "prepare_gguf_int8", lambda model: prepared.append(model))
    plain = _Model().eval()
    state = utils.eval_generate_state(plain)
    utils.restore_eval_generate_state(plain, state, release_decode = False)
    assert prepared == []
    model = _Model().eval()
    model.__dict__[gguf_packed._GGUF_INT8_MARKED] = True
    state = utils.eval_generate_state(model)
    utils.restore_eval_generate_state(model, state, release_decode = False)
    assert prepared == [model]
