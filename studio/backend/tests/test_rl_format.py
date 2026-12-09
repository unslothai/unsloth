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


def test_the_run_shows_warmup_progress_as_step_n_of_m():
    import inspect

    from core.training import trainer

    source = inspect.getsource(trainer)
    assert 'status_message = f"Format warm-up: step {step} of {steps}..."' in source


def test_the_run_fits_the_warmup_to_its_grpo_completion_cap():
    import inspect

    from core.training import trainer

    source = inspect.getsource(trainer)
    call = source[source.index("run_format_warmup(\n") :]
    call = call[: call.index("\n                    )\n")]
    assert "max_completion_length = rl_lengths(" in call and "rl_settings" in call


def test_the_tool_refusal_and_the_offline_skip_come_before_the_warmup():
    # A refused dataset costs no SFT steps, and an offline run without the warm-up set still trains.
    import inspect

    from core.training import trainer

    src = inspect.getsource(trainer)
    refuse = src.index("for rows in (rl_train, eval_dataset):\n")
    load = src.index("warmup_source = load_warmup_source()")
    run = src.index("run_format_warmup(\n")
    assert refuse < load < run
    assert "if not hf_env_offline():\n" in src[load:run]
    assert "self._record_warning(warmup_offline_warning())" in src[load:run]
    assert rl_format.WARMUP_DATASET in rl_format.warmup_offline_warning()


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


def test_the_python_reward_worker_starts_before_the_warmup_and_is_handed_on():
    # A Python reward that can't load fails the run before any SFT step, not after the warm-up.
    import inspect

    from core.training import trainer

    src = inspect.getsource(trainer)
    start = src.index("reward_worker = start_reward_worker(")
    run = src.index("run_format_warmup(\n")
    build = src.index("self.trainer = build_rl_trainer(")
    assert start < run < build
    assert "reward_worker = reward_worker," in src[build:]
    # A failed warm-up or trainer build closes the worker; only a built trainer owns it.
    failed = src.index("except BaseException:", build)
    assert "reward_worker.close()" in src[failed : failed + 300]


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
