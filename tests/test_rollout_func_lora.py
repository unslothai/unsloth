# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""fast_inference: a rollout_func that calls vLLM itself (like TRL's openenv helper) samples with the LoRA in training."""

import ast
import contextlib
import importlib.util
import sys
import threading
import types
from pathlib import Path

import pytest

MODELS = Path(__file__).resolve().parents[1] / "unsloth" / "models"


def _module():
    spec = importlib.util.spec_from_file_location("_rollout_lora_test", MODELS / "_rollout_lora.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Engine:
    shared_weights = True

    def __init__(self):
        self.requests, self.rpc = [], []

    def generate(
        self,
        prompts,
        sampling_params = None,
        *,
        use_tqdm = True,
        lora_request = None,
    ):
        self.requests.append(lora_request)
        return prompts

    def chat(
        self,
        messages,
        sampling_params = None,
        use_tqdm = True,
        lora_request = None,
    ):
        self.requests.append(lora_request)
        return messages

    def collective_rpc(self, method, *args):
        self.rpc.append(method)


def _trainer(rollout_func = None, **kwargs):
    loads = []

    def load_lora(name, load_tensors = False):
        loads.append((name, load_tensors))
        return f"lora {len(loads)}"

    engine = kwargs.pop("engine", None) or Engine()
    return types.SimpleNamespace(
        use_vllm = kwargs.pop("use_vllm", True),
        rollout_func = rollout_func,
        loads = loads,
        model = object(),
        accelerator = types.SimpleNamespace(num_processes = kwargs.pop("ranks", 1)),
        vllm_generation = types.SimpleNamespace(llm = engine, _unsloth_load_lora = load_lora),
    )


def _rollout(prompts, trainer):
    llm = trainer.vllm_generation.llm
    llm.generate(prompts, sampling_params = None, use_tqdm = False)
    llm.generate(prompts, lora_request = None)
    llm.chat(prompts)
    llm.chat(prompts, None, False, "mine")
    llm.generate(prompts, lora_request = "mine")
    llm.collective_rpc("reload_weights")
    llm.collective_rpc("sleep")
    return "rows"


def test_every_direct_call_gets_the_live_lora():
    trainer = _trainer(_rollout)
    engine = trainer.vllm_generation.llm
    assert _module().call_rollout_func(trainer, ["p"], trainer) == "rows"
    assert engine.requests == ["lora 1", "lora 2", "lora 3", "mine", "mine"]
    assert all(load_tensors for _, load_tensors in trainer.loads)
    assert engine.rpc == [
        "sleep"
    ]  # reload_weights would put the checkpoint over the shared weights


def test_the_engine_is_as_before_afterwards():
    def fails(prompts, trainer):
        raise RuntimeError("the game stopped")

    trainer = _trainer(fails)
    engine = trainer.vllm_generation.llm
    own = engine.chat = lambda *args, **kwargs: "own"
    with pytest.raises(RuntimeError, match = "the game stopped"):
        _module().call_rollout_func(trainer, ["p"], trainer)
    assert "generate" not in vars(engine) and "collective_rpc" not in vars(engine)
    assert engine.chat is own


@pytest.mark.parametrize("case", ["own engine", "server", "no vllm"])
def test_nothing_changes_without_a_shared_engine(case):
    trainer = _trainer(_rollout)
    engine = trainer.vllm_generation.llm
    if case == "own engine":
        engine.shared_weights = False
    elif case == "no vllm":
        trainer.use_vllm = False
    else:
        del trainer.vllm_generation.llm
        trainer.rollout_func = lambda prompts, trainer: "rows"
    assert _module().call_rollout_func(trainer, ["p"], trainer) == "rows"
    assert trainer.loads == []
    if case != "server":
        assert engine.requests == [None, None, None, "mine", "mine"]


def test_the_helper_inside_a_rollout_loads_once_per_call():
    module = _module()
    helper = module.openenv_with_lora(
        lambda trainer, prompts: trainer.vllm_generation.llm.generate(prompts)
    )
    trainer = _trainer(lambda prompts, trainer: helper(trainer, prompts))
    module.call_rollout_func(trainer, ["p"], trainer)
    helper(trainer, ["p"])  # after training, without a rollout_func around it
    assert trainer.vllm_generation.llm.requests == ["lora 1", "lora 2"]


def test_helper_calls_that_overlap_leave_no_lora_on_the_engine():
    """A starts, B starts, A ends, B ends: B must not put the methods of A back."""
    module = _module()
    both_in, a_out = threading.Barrier(2, timeout = 30), threading.Event()

    def helper(trainer, name):
        both_in.wait()
        if name == "b":
            assert a_out.wait(30)
        return trainer.vllm_generation.llm.generate([name])

    helper = module.openenv_with_lora(helper)
    trainer = _trainer()
    engine = trainer.vllm_generation.llm

    def a():
        helper(trainer, "a")
        a_out.set()

    threads = [threading.Thread(target = a), threading.Thread(target = helper, args = (trainer, "b"))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert engine.requests == ["lora 1", "lora 2"]
    assert not {"generate", "chat", "collective_rpc"} & set(vars(engine))
    engine.generate(["p"])
    assert engine.requests[-1] is None


def _zoo(monkeypatch, **names):
    zoo = types.ModuleType("unsloth_zoo.vllm_utils")
    vars(zoo).update(names)
    monkeypatch.setitem(sys.modules, "unsloth_zoo", types.ModuleType("unsloth_zoo"))
    monkeypatch.setitem(sys.modules, "unsloth_zoo.vllm_utils", zoo)


@pytest.mark.parametrize("zoo", ["new", "old", "switched off"])
def test_one_load_for_the_whole_rollout(zoo, monkeypatch):
    """The scope shares one load; a forward of the training model pauses it, as it shares its weights with vLLM."""
    torch = pytest.importorskip("torch")
    log = []

    @contextlib.contextmanager
    def scope(llm):
        log.append("open")
        try:
            yield
        finally:
            log.append("close")

    names = {
        "vllm_rollout_scope": scope,
        "vllm_rollout_scope_pause": lambda llm: log.append("pause"),
    }
    if zoo == "old":  # its scope would block calls of other threads
        del names["vllm_rollout_scope_pause"]
    if zoo == "switched off":
        monkeypatch.setenv("UNSLOTH_VLLM_ROLLOUT_SCOPE", "0")
    _zoo(monkeypatch, **names)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = torch.nn.Sequential(torch.nn.Embedding(4, 4))

        def get_input_embeddings(self):
            return self.model[0]

        def forward(self, x):
            return self.model(x)

    def rollout(prompts, trainer):
        trainer.vllm_generation.llm.generate(prompts)
        log.append("forward")
        trainer.model.model(torch.tensor([1]))  # not through the outermost module
        raise RuntimeError("the game stopped")

    trainer = _trainer(rollout)
    trainer.model = Model()
    with pytest.raises(RuntimeError, match = "the game stopped"):
        _module().call_rollout_func(trainer, ["p"], trainer)
    assert trainer.vllm_generation.llm.requests == ["lora 1"]
    if zoo == "new":
        assert log[:3] == ["open", "forward", "pause"] and log[-1] == "close"
    else:
        assert log == ["forward"]
    log.clear()
    trainer.model(torch.tensor([1]))
    assert log == [] and not any(m._forward_pre_hooks for m in trainer.model.modules())


def test_a_sharded_lora_on_several_ranks_stops(monkeypatch):
    sharded = [True]
    _zoo(monkeypatch, _lora_is_sharded = lambda model: sharded[0])
    trainer = _trainer(_rollout, ranks = 2)
    with pytest.raises(NotImplementedError, match = "DDP"):
        _module().call_rollout_func(trainer, ["p"], trainer)
    sharded[0] = False
    assert _module().call_rollout_func(trainer, ["p"], trainer) == "rows"


def test_the_trainer_calls_rollout_func_with_the_lora():
    from unsloth.models import rl, rl_replacements

    # Read from the file: after `import unsloth` the class in memory is already the patched one.
    path = Path(pytest.importorskip("trl").__file__).parent / "trainer" / "grpo_trainer.py"
    source = path.read_text(encoding = "utf-8")
    trainer = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and node.name == "GRPOTrainer"
    )
    methods = {
        node.name: ast.get_source_segment(source, node, padded = True) + "\n"
        for node in trainer.body
        if isinstance(node, ast.FunctionDef) and node.name != "__init__"
    }
    methods = {name: text for name, text in methods.items() if "self.rollout_func(" in text}
    if not methods:
        pytest.skip("this TRL calls rollout_func from its vLLM wrapper, which has its own LoRA")
    for name, text in methods.items():
        for edit in rl_replacements.RL_FUNCTIONS["grpo_trainer"]:
            text = edit(name, text)
        assert "self.rollout_func(" not in text
        assert "_unsloth_call_rollout_func(self, " in text


@pytest.mark.parametrize(
    "call, known",
    [
        ("self.rollout_func(prompts, self)", True),
        ("self.rollout_func(\n            prompts, self\n        )", True),
        ("(lambda f: f(prompts, self))(self.rollout_func)", False),
    ],
)
def test_an_unknown_call_of_rollout_func_is_reported(call, known, tmp_path, monkeypatch):
    from unsloth.models import rl

    path = tmp_path / "rollout_trainer_source.py"
    path.write_text(
        "class GRPOTrainer:\n"
        "    def __init__(self, model, args, rollout_func = None):\n"
        "        self.rollout_func = rollout_func\n\n"
        "    def _generate(self, prompts):\n"
        f"        return {call}\n",
        encoding = "utf-8",
    )
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, path.stem, module)
    spec.loader.exec_module(module)
    warnings = []
    monkeypatch.setattr(rl.logger, "warning", lambda text, *args: warnings.append(text))
    source = rl.patch_functions(module.GRPOTrainer, "grpo_trainer", "GRPOTrainer", [], [])
    compile(source, "patched", "exec")
    assert ("_unsloth_call_rollout_func(self, " in source) is known
    assert any("calls rollout_func in a way" in text for text in warnings) is not known


def test_trl_openenv_helper_samples_with_the_lora():
    utils = pytest.importorskip("trl.experimental.openenv.utils")
    from unsloth.models import rl, rl_replacements

    rl_replacements.openenv_vllm_reload_weights()
    helper = getattr(utils, "_generate_rollout_completions_colocate", None)
    helper = helper or utils.generate_rollout_completions
    assert helper._unsloth_rollout_lora
    rl_replacements.openenv_vllm_reload_weights()  # a second patch does not wrap twice
    again = getattr(utils, "_generate_rollout_completions_colocate", None)
    assert (again or utils.generate_rollout_completions) is helper
