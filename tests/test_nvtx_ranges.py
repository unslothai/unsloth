"""UNSLOTH_NVTX=1 phase ranges: CPU only, no downloads.

The helper module is loaded from its file so the test does not import the full unsloth package (which needs an
accelerator). The trainer wiring is checked at source level.
"""

import importlib.util
import os
import pathlib
import time

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULE = ROOT / "unsloth" / "utils" / "nvtx_ranges.py"
PHASES = ("unsloth::forward", "unsloth::backward", "unsloth::optimizer_step")


def _load(enabled, monkeypatch):
    monkeypatch.setenv("UNSLOTH_NVTX", "1" if enabled else "0")
    spec = importlib.util.spec_from_file_location(f"_nvtx_ranges_{int(enabled)}", MODULE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.__file__ == str(MODULE)
    return mod


def _tiny_trainer(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM, Trainer, TrainingArguments

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        max_position_embeddings = 64,
    )
    model = LlamaForCausalLM(config)
    ids = torch.randint(0, 64, (4, 16))
    data = [{"input_ids": r, "labels": r} for r in ids]
    args = TrainingArguments(
        output_dir = str(tmp_path),
        per_device_train_batch_size = 2,
        max_steps = 2,
        report_to = [],
        use_cpu = True,
        save_strategy = "no",
        logging_strategy = "no",
        disable_tqdm = True,
    )
    return Trainer(model = model, args = args, train_dataset = data)


def _profile_names(trainer):
    with torch.profiler.profile(activities = [torch.profiler.ProfilerActivity.CPU]) as prof:
        trainer.train()
    return {e.key for e in prof.key_averages()}


def test_ranges_on(monkeypatch, tmp_path):
    mod = _load(True, monkeypatch)
    assert mod.NVTX_ENABLED
    trainer = _tiny_trainer(tmp_path)
    installed = mod.maybe_install_nvtx_ranges(trainer)
    assert set(PHASES) <= set(installed)
    assert mod.maybe_install_nvtx_ranges(trainer) == []  # idempotent
    names = _profile_names(trainer)
    for phase in PHASES:
        assert phase in names, (phase, sorted(n for n in names if "unsloth" in n))


def test_ranges_off(monkeypatch, tmp_path):
    mod = _load(False, monkeypatch)
    assert not mod.NVTX_ENABLED
    trainer = _tiny_trainer(tmp_path)
    n_callbacks = len(trainer.callback_handler.callbacks)
    assert mod.maybe_install_nvtx_ranges(trainer) == []
    # Nothing wrapped, nothing added: the step runs the same code as without the feature.
    assert "compute_loss" not in vars(trainer)
    assert "backward" not in vars(trainer.accelerator)
    assert len(trainer.callback_handler.callbacks) == n_callbacks
    names = _profile_names(trainer)
    assert not [n for n in names if n.startswith("unsloth::")]


def test_grpo_phase_ranges(monkeypatch):
    mod = _load(True, monkeypatch)

    class FakeGRPO:
        def _generate(self, prompts):
            return [p + "!" for p in prompts]

        def _calculate_rewards(self, completions):
            return torch.ones(len(completions))

        def _generate_and_score_completions(self, prompts):
            return self._calculate_rewards(self._generate(prompts))

    trainer = FakeGRPO()
    installed = mod.install_nvtx_ranges(trainer)
    assert {
        "unsloth::grpo_generate_and_score",
        "unsloth::grpo_generate",
        "unsloth::grpo_score",
    } <= set(installed)
    with torch.profiler.profile(activities = [torch.profiler.ProfilerActivity.CPU]) as prof:
        out = trainer._generate_and_score_completions(["a", "b"])
    assert out.tolist() == [1.0, 1.0]
    names = {e.key for e in prof.key_averages()}
    for phase in (
        "unsloth::grpo_generate_and_score",
        "unsloth::grpo_generate",
        "unsloth::grpo_score",
    ):
        assert phase in names
    # The class is untouched: other instances keep the plain methods.
    assert not getattr(FakeGRPO._generate, "_unsloth_nvtx_wrapped", False)


def test_range_outside_compile_adds_no_graph_break(monkeypatch):
    mod = _load(True, monkeypatch)
    from torch._dynamo.utils import counters

    def run(with_range):
        torch._dynamo.reset()
        counters.clear()
        model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.GELU(), torch.nn.Linear(8, 1))
        compiled = torch.compile(model, backend = "eager")
        x = torch.randn(4, 8)
        for _ in range(2):
            if with_range:
                with mod.nvtx_range("unsloth::forward"):
                    loss = compiled(x).sum()
                with mod.nvtx_range("unsloth::backward"):
                    loss.backward()
            else:
                loss = compiled(x).sum()
                loss.backward()
        return sum(counters["graph_break"].values()), counters["stats"]["unique_graphs"]

    assert run(False) == run(True)
    assert run(True)[0] == 0


def test_trainer_wiring_source():
    trainer_src = (ROOT / "unsloth" / "trainer.py").read_text()
    rl_src = (ROOT / "unsloth" / "models" / "rl.py").read_text()
    # trl trainers (SFT, UnslothTrainer) via the patched __init__, RL generated trainers via the template.
    assert "_maybe_install_nvtx_ranges(self)" in trainer_src
    assert "if _NVTX_ENABLED:" in trainer_src
    assert "maybe_install_nvtx_ranges(self)" in rl_src


def test_off_step_time_unchanged(monkeypatch, tmp_path):
    """A/A guard: off path is the untouched Trainer, so step time matches a trainer that never saw the hook."""
    mod = _load(False, monkeypatch)

    def timed(install):
        trainer = _tiny_trainer(tmp_path)
        if install:
            mod.maybe_install_nvtx_ranges(trainer)
        t0 = time.perf_counter()
        trainer.train()
        return time.perf_counter() - t0

    timed(False)  # warm up
    base = sorted(timed(False) for _ in range(3))[1]
    off = sorted(timed(True) for _ in range(3))[1]
    assert off < base * 1.5 + 0.05, (base, off)
