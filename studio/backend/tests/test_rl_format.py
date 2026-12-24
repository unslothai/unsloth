# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import jinja2
import pytest
from pydantic import ValidationError

from core.training import rl_format
from core.training.rl_format import (
    REASONING_START,
    SYSTEM_PROMPT,
    apply_reasoning_template,
    build_warmup_dataset,
)
from models.training import TrainingStartRequest


class FakeTokenizer:
    eos_token = "</s>"
    chat_template = "original"

    def apply_chat_template(
        self,
        messages,
        tokenize = False,
        add_generation_prompt = False,
    ):
        return jinja2.Template(self.chat_template).render(
            messages = messages, eos_token = self.eos_token, add_generation_prompt = add_generation_prompt
        )

    def __call__(
        self,
        text,
        add_special_tokens = False,
    ):
        return {"input_ids": text.split()}


def _tok():
    tok = FakeTokenizer()
    apply_reasoning_template(tok)
    return tok


def test_template_matches_the_notebook_layout():
    tok = _tok()
    text = tok.apply_chat_template(
        [{"role": "user", "content": "What is 2+2?"}], add_generation_prompt = True
    )
    assert text == SYSTEM_PROMPT + "</s>" + "What is 2+2?" + REASONING_START


def test_a_row_system_prompt_replaces_the_default():
    tok = _tok()
    text = tok.apply_chat_template(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "a"},
        ]
    )
    assert text == "Be brief.</s>qa</s>"


def test_processor_and_inner_tokenizer_both_get_the_template():
    class Processor:
        chat_template = "x"

        def __init__(self):
            self.tokenizer = FakeTokenizer()

    proc = Processor()
    apply_reasoning_template(proc)
    assert proc.chat_template == proc.tokenizer.chat_template == rl_format.CHAT_TEMPLATE


ROWS = [
    {"problem": "1+1?", "generated_solution": "<think>add</think>", "expected_answer": "2"},
    {"problem": "name it", "generated_solution": "x", "expected_answer": "a cat"},
    {"problem": "big", "generated_solution": "word " * 500, "expected_answer": "3"},
    {"problem": "2+2?", "generated_solution": "four", "expected_answer": "4"},
]


def test_warmup_rows_are_numeric_short_and_formatted():
    ds = build_warmup_dataset(_tok(), max_seq_length = 400, rows = 10, dataset = ROWS)
    assert len(ds) == 2
    first = ds[0]["text"]
    assert "<think>" not in first
    assert first.endswith(f"1+1?{REASONING_START}add<end_working_out><SOLUTION>2</SOLUTION></s>")


def test_warmup_rows_are_capped():
    assert len(build_warmup_dataset(_tok(), 400, rows = 1, dataset = ROWS)) == 1


def test_warmup_answers_fit_the_grpo_completion_cap():
    # The notebook's cap is the context minus the prompt, which every warm-up answer fits; a
    # tighter cap keeps only the examples whose answer GRPO would not cut off.
    long_answer = {"problem": "q", "generated_solution": "step " * 60, "expected_answer": "5"}
    rows = [ROWS[0], long_answer, ROWS[3]]
    assert len(build_warmup_dataset(_tok(), 400, rows = 10, dataset = rows)) == 3
    kept = build_warmup_dataset(_tok(), 400, rows = 10, dataset = rows, max_completion_length = 20)
    assert len(kept) == 2 and all("step step" not in t for t in kept["text"])
    with pytest.raises(ValueError, match = "max completion length"):
        build_warmup_dataset(_tok(), 400, rows = 10, dataset = [long_answer], max_completion_length = 20)


def test_the_default_completion_cap_fits_every_warmup_example():
    from core.training.rl import rl_lengths
    for context in (2048, 4096, 8192):
        assert rl_lengths("grpo", context, {})[1] >= context // 2


@pytest.mark.parametrize(
    "kw, steps",
    [
        (dict(grpo_reasoning_format = True), 100),
        (dict(grpo_reasoning_format = True, max_seq_length = 1024), 0),
        (dict(), 0),
        (dict(grpo_reasoning_format = True, grpo_format_warmup_steps = 0), 0),
        (dict(grpo_reasoning_format = True, grpo_format_warmup_steps = 30), 30),
    ],
)
def test_the_reasoning_format_defaults_to_the_notebooks_warmup(kw, steps):
    assert _request(**kw).grpo_format_warmup_steps == steps


@pytest.mark.parametrize(
    "kw, completion",
    [
        # The Colab A/B setup: prompt 256, cap 512 at a 2048 context left no warm-up answer.
        (dict(rl_max_prompt_length = 256, grpo_max_completion_length = 512), 1024),
        (dict(grpo_max_completion_length = 1500), 1500),
        (dict(), None),
        (dict(grpo_format_warmup_steps = 0, grpo_max_completion_length = 512), 512),
    ],
)
def test_the_warmup_raises_a_completion_cap_its_answers_dont_fit(kw, completion):
    request = _request(grpo_reasoning_format = True, max_seq_length = 2048, **kw)
    assert request.grpo_max_completion_length == completion


def test_a_prompt_that_leaves_no_room_for_the_warmup_is_a_clear_error():
    with pytest.raises(ValueError, match = "lower the max prompt length from 1500"):
        _request(
            grpo_reasoning_format = True,
            max_seq_length = 2048,
            rl_max_prompt_length = 1500,
            grpo_max_completion_length = 512,
        )


def test_nothing_fits_is_a_clear_error():
    with pytest.raises(ValueError, match = "max sequence length"):
        build_warmup_dataset(_tok(), max_seq_length = 4, rows = 10, dataset = ROWS)


def _request(**kw):
    base = dict(
        model_name = "unsloth/Qwen3-4B-Base",
        training_type = "LoRA/QLoRA",
        hf_dataset = "openai/gsm8k",
        format_type = "auto",
        objective = "grpo",
        grpo_rewards = [{"name": "r"}],
    )
    return TrainingStartRequest(**{**base, **kw})


def test_warmup_needs_the_reasoning_format():
    with pytest.raises(ValidationError, match = "reasoning format"):
        _request(grpo_format_warmup_steps = 50)
    ok = _request(grpo_format_warmup_steps = 50, grpo_reasoning_format = True, max_seq_length = 2048)
    assert ok.grpo_format_warmup_steps == 50


def test_warmup_needs_room_for_its_examples():
    with pytest.raises(ValidationError, match = "2048 or more"):
        _request(grpo_format_warmup_steps = 50, grpo_reasoning_format = True, max_seq_length = 1024)


def test_warmup_steps_are_bounded():
    with pytest.raises(ValidationError):
        _request(grpo_format_warmup_steps = 5000, grpo_reasoning_format = True)


def test_a_resumed_run_skips_the_warmup():
    settings = {"format_warmup_steps": 50}
    assert rl_format.warmup_steps_to_run(settings, "grpo", resuming = False) == 50
    assert rl_format.warmup_steps_to_run(settings, "grpo", resuming = True) == 0
    assert rl_format.warmup_steps_to_run(settings, "dpo", resuming = False) == 0


def test_the_reasoning_format_refuses_rows_with_tools():
    from datasets import Dataset

    from core.training.rl import reasoning_format_refusal

    user = {"role": "user", "content": "q"}
    plain = Dataset.from_list([{"prompt": [user]}])
    assert reasoning_format_refusal(plain) is None
    tool = {"type": "function", "function": {"name": "add"}}
    assert "tool" in reasoning_format_refusal(
        Dataset.from_list([{"prompt": [user], "tools": [tool]}])
    )
    turns = [user, {"role": "tool", "content": "4"}]
    assert "tool" in reasoning_format_refusal(Dataset.from_list([{"prompt": turns}]))
    legacy = [
        user,
        {"role": "assistant", "content": "", "function_call": {"name": "add", "arguments": "{}"}},
    ]
    assert "tool" in reasoning_format_refusal(Dataset.from_list([{"prompt": legacy}]))


def test_resume_payload_keeps_the_reasoning_format_and_warmup():
    stored = {"reasoning_format": True, "format_warmup_steps": 50}
    req = _request(rl_settings = stored, max_seq_length = 2048)
    assert req.grpo_reasoning_format and req.grpo_format_warmup_steps == 50


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("add them<end_working_out><SOLUTION>1,234</SOLUTION>", [3.0, 3.0, 3.5]),
        ("add them<end_working_out><SOLUTION>12</SOLUTION>", [3.0, 0.0, -1.5]),
        ("no tags, 1234", [0.0, 0.0, -2.5]),
        ("add them<end_working_out><SOLUTION>1,234</SOLUTION>\n", [3.0, 3.0, 3.5]),
        ("add them<end_working_out><SOLUTION>1,234</SOLUTION>\nmore text", [0.0, 3.0, 3.5]),
    ],
)
def test_bundled_solution_rewards_read_the_reasoning_format(reply, expected):
    from core.training.rewards import get_reward, preview_scores

    specs = [get_reward(n) for n in ("solution-format", "solution-exact", "solution-numeric")]
    scores, _ = preview_scores(specs, reply, reference = "So the total is #### 1234")
    assert [s["score"] for s in scores] == expected


def test_warmup_reports_step_n_of_m_and_stops_on_cancel():
    from types import SimpleNamespace

    from core.training.rl_format import warmup_callback

    seen, stop = [], [False]
    callback = warmup_callback(20, lambda: stop[0], lambda step, steps: seen.append((step, steps)))
    control = SimpleNamespace(should_training_stop = False)
    callback.on_step_end(None, SimpleNamespace(global_step = 7), control)
    assert seen == [(7, 20)] and not control.should_training_stop
    stop[0] = True
    callback.on_step_end(None, SimpleNamespace(global_step = 8), control)
    assert seen[-1] == (8, 20) and control.should_training_stop


def test_the_warmup_reads_the_source_it_was_handed(monkeypatch):
    monkeypatch.setattr(rl_format, "load_warmup_source", lambda: pytest.fail("loaded again"))
    assert len(build_warmup_dataset(_tok(), 400, rows = 10, dataset = ROWS)) > 0


def test_the_warmup_optimizer_is_normalised_for_xpu():
    assert rl_format._warmup_optimizer("cuda") == "adamw_8bit"
    assert rl_format._warmup_optimizer("xpu") == "adamw_torch"


def test_the_reasoning_format_refuses_turns_its_template_drops():
    from datasets import Dataset

    from core.training.rl import reasoning_format_refusal

    system = {"role": "system", "content": "s"}
    user = {"role": "user", "content": "q"}
    assert reasoning_format_refusal(Dataset.from_list([{"prompt": [system, user]}])) is None
    developer = [{"role": "developer", "content": "d"}, user]
    assert "developer" in reasoning_format_refusal(Dataset.from_list([{"prompt": developer}]))
    late_system = [user, {"role": "assistant", "content": "a"}, system, user]
    assert "system" in reasoning_format_refusal(Dataset.from_list([{"prompt": late_system}]))


def test_the_reasoning_format_refuses_eval_rows_it_would_drop_turns_from(monkeypatch):
    # Tool-free training rows don't vouch for a separate eval set.
    pytest.importorskip("trl")
    from datasets import Dataset

    from core.training import rl

    train = Dataset.from_list([{"prompt": [{"role": "user", "content": "1+1?"}]}])
    tool_turn = {"role": "tool", "content": "2"}
    eval_rows = Dataset.from_list([{"prompt": [{"role": "user", "content": "1+1?"}, tool_turn]}])
    monkeypatch.setattr(rl, "render_grpo_prompts", lambda *a, **k: pytest.fail("rendered"))
    with pytest.raises(ValueError, match = "tool"):
        rl.build_rl_trainer(
            "grpo",
            model = None,
            tokenizer = None,
            train_dataset = train,
            eval_dataset = eval_rows,
            config_args = {"output_dir": "o"},
            settings = {"reasoning_format": True},
            reward_specs = [{"name": "r", "kind": "rule", "rule": {"type": "length", "max": 10}}],
        )


def test_start_reward_worker_skips_rule_only_runs_and_uses_the_one_handed_in():
    from core.training import rl

    assert rl.start_reward_worker([{"name": "a", "kind": "rule"}], {}) is None

    class Worker:
        isolation = {"os_isolation": True}
        started = 0

        def __init__(self, specs, mode):
            self.mode = mode

        def start(self):
            Worker.started += 1
            return self

    py = [{"name": "p", "kind": "python"}]
    worker = rl.start_reward_worker(py, {"python_reward_isolation": "auto"}, worker_cls = Worker)
    assert worker.mode == "auto" and Worker.started == 1
    funcs = rl._reward_funcs(py, Worker, lambda specs, w: [w], lambda s: None, worker = worker)
    assert funcs == [worker] and Worker.started == 1


@pytest.mark.parametrize(
    "reply, reference, numeric",
    [
        ("<end_working_out><SOLUTION>72 apples</SOLUTION>", "#### 72", 3.5),
        ("<end_working_out><SOLUTION>\\boxed{72}</SOLUTION>", "#### 72", 3.5),
        ("<end_working_out><SOLUTION>$72</SOLUTION>", "#### 72", 3.5),
        ("<end_working_out><SOLUTION>71</SOLUTION>", "#### 72", -1.5),
        ("<end_working_out><SOLUTION>-3 degrees</SOLUTION>", "#### -3", 3.5),
        ("<end_working_out><SOLUTION>1,234.5</SOLUTION>", "#### 1234.5", 3.5),
        ("<SOLUTION>9</SOLUTION> then <SOLUTION>72</SOLUTION>", "#### 72", 3.5),
        ("<SOLUTION>none</SOLUTION> 72", "#### 72", -2.5),
        ("<SOLUTION>72</SOLUTION><SOLUTION>unknown</SOLUTION>", "#### 72", -2.5),
        ("<SOLUTION>-$72</SOLUTION>", "#### -72", 3.5),
        ("<SOLUTION>\u221272</SOLUTION>", "#### -72", 3.5),
        ("<SOLUTION>\n- 72</SOLUTION>", "#### 72", 3.5),
        ("<SOLUTION>-$ 72</SOLUTION>", "#### -72", 3.5),
        ("<SOLUTION>.5</SOLUTION>", "#### 0.5", 3.5),
        ("<SOLUTION>No.5</SOLUTION>", "#### 5", 3.5),
        ("<SOLUTION>3/4 cup</SOLUTION>", "#### 0.75", 3.5),
        ("<SOLUTION>\\frac{3}{4}</SOLUTION>", "#### 3/4", 3.5),
        ("<SOLUTION>3/4</SOLUTION>", "#### 3", -1.5),
        ("<SOLUTION>3 \\times 10^8</SOLUTION>", "#### 300000000", 3.5),
        ("<SOLUTION>10^{-2}</SOLUTION>", "#### 0.01", 3.5),
        ("<SOLUTION>.5e-3</SOLUTION>", "#### 0.0005", 3.5),
        ("<SOLUTION>6 x 10 = 60</SOLUTION>", "#### 6", 3.5),
        ("<SOLUTION>3/-4</SOLUTION>", "#### -0.75", 3.5),
        ("<SOLUTION>\\frac{3}{-4}</SOLUTION>", "#### -0.75", 3.5),
        ("<SOLUTION>\\frac{1,000}{8}</SOLUTION>", "#### 125", 3.5),
        ("<SOLUTION>5/hour</SOLUTION>", "#### 5", 3.5),
        ("<SOLUTION>12/25/2024</SOLUTION>", "#### 12", 3.5),
    ],
)
def test_solution_numeric_reads_the_leading_number_like_the_notebooks(reply, reference, numeric):
    from core.training.rewards import get_reward, make_reward_func

    reward = make_reward_func(get_reward("solution-numeric"))
    question = "Natalia sold 48 clips in April and 24 in May. How many?\n"
    assert reward(completions = [reply], answer = [question + reference]) == [numeric]


@pytest.mark.parametrize(
    "reply, score",
    [("$72", 3.0), ("$ 72", 3.0), ("72", 3.0), ("71", 0.0), ("72 apples", 0.0)],
)
def test_solution_exact_ignores_a_currency_sign(reply, score):
    from core.training.rewards import get_reward, make_reward_func
    reward = make_reward_func(get_reward("solution-exact"))
    assert reward(completions = [f"<SOLUTION>{reply}</SOLUTION>"], answer = ["#### 72"]) == [score]


def _no_eos_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    inner = Tokenizer(models.WordLevel({"[UNK]": 0, "q": 1}, unk_token = "[UNK]"))
    inner.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object = inner, unk_token = "[UNK]")


def test_a_tokenizer_with_no_eos_renders_the_template_without_one():
    tok = _no_eos_tokenizer()
    assert tok.eos_token is None
    apply_reasoning_template(tok)
    text = tok.apply_chat_template(
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
        tokenize = False,
    )
    assert text == SYSTEM_PROMPT + "qa"
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "q"}], tokenize = False, add_generation_prompt = True
    )
    assert prompt == SYSTEM_PROMPT + "q" + REASONING_START


@pytest.fixture
def real_trl(monkeypatch):
    # On a Mac, importing unsloth elsewhere in the session swaps trl's SFT names for MLX shims.
    trl = pytest.importorskip("trl")
    from trl.trainer.sft_config import SFTConfig
    from trl.trainer.sft_trainer import SFTTrainer

    monkeypatch.setattr(trl, "SFTConfig", SFTConfig)
    monkeypatch.setattr(trl, "SFTTrainer", SFTTrainer)
    return trl


class _FakeSFTTrainer:
    seen: dict = {}

    def __init__(self, **kw):
        _FakeSFTTrainer.seen = kw

    def train(self):
        self.trained = True


def test_the_warmup_runs_one_example_per_step_whatever_the_grpo_batch(
    monkeypatch, tmp_path, real_trl
):
    # The notebooks pre fine-tune at batch 1, accumulation 1; GRPO's batch is sized for generations.
    monkeypatch.setattr(real_trl, "SFTTrainer", _FakeSFTTrainer)
    monkeypatch.setattr(rl_format, "_warmup_optimizer", lambda device_backend = None: "adamw_torch")
    config = {
        "output_dir": str(tmp_path),
        "max_seq_length": 400,
        "per_device_train_batch_size": 8,
        "gradient_accumulation_steps": 4,
        "report_to": "none",
    }
    trainer = rl_format.run_format_warmup(None, _tok(), config, 30, dataset = ROWS * 40)
    args = _FakeSFTTrainer.seen["args"]
    assert (args.per_device_train_batch_size, args.gradient_accumulation_steps) == (1, 1)
    assert args.max_steps == 30 and args.max_length == 400
    # Two examples per step are tokenized, not batch x accumulation x 2.
    assert len(_FakeSFTTrainer.seen["train_dataset"]) == 64
    assert trainer.trained


@pytest.mark.parametrize("on", [True, False])
def test_the_warmup_keeps_the_runs_gradient_checkpointing(monkeypatch, tmp_path, real_trl, on):
    monkeypatch.setattr(real_trl, "SFTTrainer", _FakeSFTTrainer)
    monkeypatch.setattr(rl_format, "_warmup_optimizer", lambda device_backend = None: "adamw_torch")
    config = {"output_dir": str(tmp_path), "max_seq_length": 400, "report_to": "none"}
    config["gradient_checkpointing"] = on
    if on:
        config["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    rl_format.run_format_warmup(None, _tok(), config, 30, dataset = ROWS * 40)
    args = _FakeSFTTrainer.seen["args"]
    assert args.gradient_checkpointing is on
    assert args.gradient_checkpointing_kwargs == ({"use_reentrant": False} if on else None)


def test_the_warmup_trains_a_tiny_model_for_real(monkeypatch, tmp_path, real_trl):
    # Built from a config, so nothing is downloaded; the rows stand in for OpenMathReasoning.
    torch = pytest.importorskip("torch")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    words = "<pad> </s> [UNK] 1+1? 2+2? add four 2 4".split()
    words += [REASONING_START, "<end_working_out>", "<SOLUTION>", "</SOLUTION>"]
    inner = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token = "[UNK]"))
    inner.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object = inner, unk_token = "[UNK]", eos_token = "</s>", pad_token = "<pad>"
    )
    apply_reasoning_template(tok)
    torch.manual_seed(0)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size = len(words),
            hidden_size = 16,
            intermediate_size = 32,
            num_hidden_layers = 1,
            num_attention_heads = 2,
            num_key_value_heads = 2,
            max_position_embeddings = 2048,
        )
    )
    monkeypatch.setattr(rl_format, "_warmup_optimizer", lambda device_backend = None: "adamw_torch")
    monkeypatch.setattr(rl_format, "load_warmup_source", lambda: pytest.fail("downloaded"))
    # Unsloth's trainers pin one GPU; this plain model would get one example per visible GPU.
    gpus = min(torch.cuda.device_count(), 1)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: gpus)
    before = [p.detach().cpu().clone() for p in model.parameters()]
    rows = [ROWS[0], ROWS[3]] * 4
    seen = []
    trainer = rl_format.run_format_warmup(
        model,
        tok,
        {
            "output_dir": str(tmp_path),
            "max_seq_length": 2048,
            "report_to": "none",
            "per_device_train_batch_size": 4,
            "gradient_accumulation_steps": 2,
        },
        3,
        dataset = rows,
        on_step = lambda step, steps: seen.append((step, steps)),
    )
    assert seen == [(1, 3), (2, 3), (3, 3)]
    metrics = trainer.state.log_history[-1]
    assert metrics["train_loss"] > 0
    # Three single-example steps over eight rows.
    assert metrics["epoch"] == pytest.approx(3 / 8)
    assert any(not torch.equal(a, b.detach().cpu()) for a, b in zip(before, model.parameters()))


class _Worker:
    def __init__(self, log):
        self.log = log
        self.closed = False

    def close(self):
        self.closed = True
        self.log.append("close")


def _wire(
    monkeypatch,
    *,
    offline = False,
    load = None,
    warmup = None,
):
    from core.training import rl
    import utils.utils

    log, calls = [], {}
    worker = _Worker(log)

    def start(specs, settings):
        log.append("worker")
        calls["worker"] = (specs, settings)
        return worker

    def source():
        log.append("load")
        return load() if load else ROWS

    def run(model, tokenizer, config_args, steps, **kw):
        log.append("warmup")
        calls["warmup"] = dict(kw, steps = steps, tokenizer = tokenizer)
        kw["on_step"](3, steps)
        if warmup:
            warmup()
        return "warmup trainer"

    monkeypatch.setattr(rl, "start_reward_worker", start)
    monkeypatch.setattr(rl_format, "load_warmup_source", source)
    monkeypatch.setattr(rl_format, "run_format_warmup", run)
    monkeypatch.setattr(utils.utils, "hf_env_offline", lambda: offline)
    return log, calls, worker


def _build(**kw):
    from datasets import Dataset

    statuses, warnings = [], []
    log = kw.pop("log")
    settings = kw.pop("settings", {"reasoning_format": True, "format_warmup_steps": 30})
    fail_build = kw.pop("fail_build", False)

    def build(worker):
        log.append("build")
        if fail_build:
            raise RuntimeError("build failed")
        return ("trainer", worker)

    args = dict(
        objective = "grpo",
        rl_settings = settings,
        resuming = False,
        model = None,
        tokenizer = "tok",
        train_dataset = Dataset.from_list([{"prompt": [{"role": "user", "content": "q"}]}]),
        eval_dataset = None,
        config_args = {"max_seq_length": 2048},
        reward_specs = [{"name": "p", "kind": "python"}],
        build = build,
        should_stop = lambda: False,
        on_stopped = lambda warmup: log.append(("stopped", warmup)),
        on_status = statuses.append,
        on_warning = warnings.append,
    )
    args.update(kw)
    return rl_format.warmup_then_build(**args), statuses, warnings


def test_the_worker_and_the_warmup_come_before_the_trainer_which_gets_the_worker(monkeypatch):
    # A Python reward that can't load fails the run before any SFT step, not after the warm-up.
    from core.training.rl import rl_lengths

    log, calls, worker = _wire(monkeypatch)
    settings = {"reasoning_format": True, "format_warmup_steps": 30, "max_completion_length": 512}
    trainer, statuses, warnings = _build(log = log, settings = settings)
    assert log == ["worker", "load", "warmup", "build"]
    assert trainer == ("trainer", worker) and not worker.closed
    assert calls["worker"] == ([{"name": "p", "kind": "python"}], settings)
    assert calls["warmup"]["steps"] == 30 and calls["warmup"]["dataset"] == ROWS
    # Fitted to the GRPO completion cap, so it never teaches answers GRPO cuts off.
    assert calls["warmup"]["max_completion_length"] == rl_lengths("grpo", 2048, settings)[1]
    assert statuses == ["Format warm-up 0% (0/30)", "Format warm-up 10% (3/30)"]
    assert warnings == []


def test_rows_the_format_refuses_cost_no_worker_and_no_warmup(monkeypatch):
    from datasets import Dataset

    log, _, _ = _wire(monkeypatch)
    turns = [{"role": "user", "content": "q"}, {"role": "tool", "content": "4"}]
    with pytest.raises(ValueError, match = "tool"):
        _build(log = log, eval_dataset = Dataset.from_list([{"prompt": turns}]))
    assert log == []


def test_offline_without_the_warmup_set_skips_it_and_still_trains(monkeypatch):
    def missing():
        raise OSError("not cached")

    log, _, worker = _wire(monkeypatch, offline = True, load = missing)
    trainer, statuses, warnings = _build(log = log)
    assert log == ["worker", "load", "build"] and trainer == ("trainer", worker)
    assert warnings == [rl_format.warmup_offline_warning()] and statuses == []
    assert rl_format.WARMUP_DATASET in warnings[0]


def test_online_a_failed_warmup_load_fails_the_run_and_closes_the_worker(monkeypatch):
    def missing():
        raise OSError("not cached")

    log, _, worker = _wire(monkeypatch, load = missing)
    with pytest.raises(OSError):
        _build(log = log)
    assert log == ["worker", "load", "close"] and worker.closed


@pytest.mark.parametrize("where", ["warmup", "build"])
def test_a_failed_warmup_or_build_closes_the_worker(monkeypatch, where):
    def boom():
        raise RuntimeError("warm-up failed")

    log, _, worker = _wire(monkeypatch, warmup = boom if where == "warmup" else None)
    with pytest.raises(RuntimeError):
        _build(log = log, fail_build = where == "build")
    assert worker.closed and log[-1] == "close"


def test_a_cancel_during_the_warmup_returns_no_trainer(monkeypatch):
    log, _, worker = _wire(monkeypatch)
    trainer, _, _ = _build(log = log, should_stop = lambda: True)
    assert trainer is None and log[:4] == ["worker", "load", "warmup", "close"]
    assert log[4:] == [("stopped", "warmup trainer")]


def test_a_cancel_only_rank_0_hears_stops_every_rank(monkeypatch):
    from core.training import parallel_launch

    monkeypatch.setattr(parallel_launch, "sync_stop", lambda stop, save: (True, save))
    log, _, worker = _wire(monkeypatch)
    trainer, _, _ = _build(log = log, should_stop = lambda: False)
    assert trainer is None and worker.closed and "build" not in log


@pytest.mark.parametrize("save", [True, False])
def test_stop_and_save_in_the_warmup_saves_the_model_and_no_checkpoint(tmp_path, save):
    from types import SimpleNamespace

    from core.training.trainer import UnslothTrainer

    saved, progress = [], []
    args = SimpleNamespace(output_dir = str(tmp_path / "format-warmup"))
    warmup = SimpleNamespace(
        args = args,
        save_model = lambda: saved.append(args.output_dir),
        _save_checkpoint = lambda *a, **k: pytest.fail("a GRPO resume would load SFT state"),
    )
    run = SimpleNamespace(
        should_stop = True,
        save_on_stop = save,
        gguf_file = None,
        tokenizer = SimpleNamespace(save_pretrained = saved.append),
        _early_stopping = None,
        _early_stopping_summary = lambda: "",
        _report_fp8_lora_gemms = lambda: None,
        _patch_adapter_config = lambda _d: None,
        _update_progress = lambda **k: progress.append(k["status_message"]),
    )
    run._finalize_training = UnslothTrainer._finalize_training.__get__(run)
    UnslothTrainer._finish_stopped_warmup(run, warmup, str(tmp_path))
    assert saved == ([str(tmp_path)] * 2 if save else [])
    assert progress[0].startswith("Training stopped" if save else "Training cancelled")


def test_a_resume_skips_the_warmup_and_leaves_the_worker_to_the_trainer(monkeypatch):
    log, _, _ = _wire(monkeypatch)
    trainer, statuses, _ = _build(log = log, resuming = True)
    assert log == ["build"] and trainer == ("trainer", None) and statuses == []


@pytest.mark.parametrize(
    "beta, peft, warned",
    [(0.04, True, True), (0.0, True, False), (None, True, False), (0.04, False, False)],
)
def test_a_lora_run_with_kl_beta_is_warned_the_reference_predates_the_warmup(
    monkeypatch, beta, peft, warned
):
    from types import SimpleNamespace

    log, _, _ = _wire(monkeypatch)
    model = SimpleNamespace(peft_config = {"default": object()} if peft else None)
    settings = {"reasoning_format": True, "format_warmup_steps": 30, "beta": beta}
    _, _, warnings = _build(log = log, settings = settings, model = model)
    assert warnings == ([rl_format.warmup_beta_warning()] if warned else [])


def test_the_frontend_preview_shows_the_system_prompt_training_uses():
    # The Train page previews the reasoning prompt from its own copy of this string.
    import json
    import re
    from pathlib import Path

    from core.training.rl_format import SYSTEM_PROMPT

    ts = (Path(__file__).resolve().parents[2] / "frontend/src/config/training.ts").read_text(
        encoding = "utf-8"
    )
    literal = re.search(r'GRPO_REASONING_SYSTEM_PROMPT =\s*("(?:[^"\\]|\\.)*");', ts)
    assert literal, "GRPO_REASONING_SYSTEM_PROMPT is no longer a single string literal"
    assert json.loads(literal.group(1)) == SYSTEM_PROMPT


def test_the_warmup_status_is_the_counted_shape_the_train_page_draws_as_a_bar():
    import re
    from pathlib import Path

    ts = (
        Path(__file__).resolve().parents[2] / "frontend/src/features/studio/preparation-progress.ts"
    ).read_text(encoding = "utf-8")
    source = re.search(r"const COUNTED_PREPARATION_RE =\s*/(.+)/;", ts).group(1)
    counted = re.compile(source.replace("(?<", "(?P<"))
    for step, steps, pct in ((0, 100, "0"), (37, 100, "37"), (3, 30, "10"), (30, 30, "100")):
        match = counted.match(rl_format.warmup_status(step, steps))
        assert match, rl_format.warmup_status(step, steps)
        assert (match["percent"], match["current"], match["total"]) == (pct, str(step), str(steps))
    # The status route maps these words to other phases; the warm-up must stay in `training`.
    lowered = rl_format.warmup_status(5, 100).lower()
    assert not any(
        k in lowered
        for k in (
            "loading",
            "importing",
            "preparing",
            "initializing",
            "configuring",
            "saving",
            "merging",
        )
    )
