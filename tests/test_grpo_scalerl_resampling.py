"""GRPO ScaleRL (arXiv 2510.13786): No-Positive-Resampling sampler + pass-rate counters, truncation warning."""

import ast
import inspect
import logging
import os
import textwrap
import types
from collections import defaultdict

import pytest
import torch

from unsloth.models import rl_replacements as R  # noqa: E402

# Optional: a checkout holding temp/upstream_rl/trl (TRL main) to check the anchors there too.
WS = os.environ.get("UNSLOTH_TEST_UPSTREAM_ROOT", "")


def _trl_sources():
    import importlib.util

    trl_dir = importlib.util.find_spec("trl").submodule_search_locations[0]
    out = {
        "installed": open(
            os.path.join(trl_dir, "trainer", "grpo_trainer.py"), encoding = "utf-8"
        ).read()
    }
    up = os.path.join(WS, "temp/upstream_rl/trl/trl/trainer/grpo_trainer.py")
    if os.path.exists(up):
        out["upstream"] = open(up, encoding = "utf-8").read()
    return out


def _method(src, name):
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "GRPOTrainer":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    lines = src.splitlines(keepends = True)
                    start = item.lineno - 1 - len(item.decorator_list)
                    return "".join(lines[start : item.end_lineno])
    return None


@pytest.mark.parametrize("which", ["installed", "upstream"])
def test_hooks_install_on_trl_sources(which):
    srcs = _trl_sources()
    if which not in srcs:
        pytest.skip("no upstream TRL clone")
    src = srcs[which]
    sampler = _method(src, "_get_train_sampler")
    out = R.grpo_trainer_scalerl_hooks("_get_train_sampler", sampler)
    assert out.count("return _unsloth_grpo_npr_sampler(self, RepeatSampler(") == 1
    ast.parse(textwrap.dedent(out))
    found_trunc = found_npr = False
    for name in ("_generate", "_generate_and_score_completions"):
        body = _method(src, name)
        new = R.grpo_trainer_scalerl_hooks(name, body)
        ast.parse(textwrap.dedent(new))
        found_trunc |= "_unsloth_grpo_truncation_warn(self, mode)" in new
        found_npr |= (
            "_unsloth_grpo_npr_record(self, mode, _unsloth_npr_keys, rewards_per_func)" in new
        )
        if "_unsloth_grpo_npr_record(" in new:
            assert "_unsloth_npr_keys = _unsloth_grpo_npr_row_keys(inputs)" in new
    assert found_trunc and found_npr
    # Other methods pass through untouched.
    other = _method(src, "_get_eval_sampler")
    assert R.grpo_trainer_scalerl_hooks("_get_eval_sampler", other) == other


def _repeat_sampler(
    n,
    G,
    prompts_per_chunk,
    repeat,
    seed = 0,
):
    from trl.trainer.utils import RepeatSampler
    data = [{"prompt": [{"role": "user", "content": f"q{i}"}], "answer": str(i)} for i in range(n)]
    return data, RepeatSampler(
        data,
        mini_repeat_count = G,
        batch_size = prompts_per_chunk,
        repeat_count = repeat,
        shuffle = True,
        seed = seed,
    )


def _trainer(G):
    t = types.SimpleNamespace()
    t.num_generations = G
    t.reward_weights = torch.tensor([1.0, 0.5])
    t.accelerator = types.SimpleNamespace(num_processes = 1)
    t._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
    return t


def test_off_by_default_identity(monkeypatch):
    monkeypatch.delenv("UNSLOTH_GRPO_NO_POSITIVE_RESAMPLING", raising = False)
    _, s = _repeat_sampler(12, 2, 3, 2)
    cls = type(s)
    assert R._unsloth_grpo_npr_sampler(_trainer(2), s) is s and type(s) is cls
    t = _trainer(2)
    R._unsloth_grpo_npr_record(
        t, "train", R._unsloth_grpo_npr_row_keys([{"prompt": "a"}] * 2), torch.ones(2, 2)
    )
    assert not hasattr(t, "_unsloth_npr_stats")


def test_same_stream_without_solved(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GRPO_NO_POSITIVE_RESAMPLING", "1")
    _, a = _repeat_sampler(13, 4, 3, 2, seed = 5)
    _, b = _repeat_sampler(13, 4, 3, 2, seed = 5)
    R._unsloth_grpo_npr_sampler(_trainer(4), b)
    assert list(a) == list(b)
    assert len(b) == len(a)


def test_solved_prompts_dropped_next_epoch(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GRPO_NO_POSITIVE_RESAMPLING", "1")
    G, per_chunk, repeat = 4, 3, 2
    data, s = _repeat_sampler(15, G, per_chunk, repeat, seed = 1)
    t = _trainer(G)
    s = R._unsloth_grpo_npr_sampler(t, s)
    epoch1 = list(s)
    # One generation batch: prompts 0..4, rewards [correct, format]; prompt 1 and 3 pass 4 / 4,
    # prompt 2 passes 3 / 4 (0.75 < 0.9), prompt 4 has one unscored completion and 3 / 3 passes.
    inputs, rows = [], []
    for i in range(5):
        for g in range(G):
            inputs.append(data[i])
            if i in (1, 3):
                rows.append([1.0, 0.0])
            elif i == 2:
                rows.append([1.0, 0.0] if g < 3 else [0.0, 1.0])
            elif i == 4:
                rows.append([float("nan"), float("nan")] if g == 0 else [1.0, 0.2])
            else:
                rows.append([0.0, 1.0])
    R._unsloth_grpo_npr_record(t, "train", R._unsloth_grpo_npr_row_keys(inputs), torch.tensor(rows))
    solved_keys = {R._unsloth_grpo_npr_key(data[i]) for i in (1, 3, 4)}
    assert t._unsloth_npr_solved == solved_keys
    assert t._metrics["train"]["npr/solved_prompts"] == [3.0]
    epoch2 = list(s)
    seen = set(epoch2)
    assert seen.isdisjoint({1, 3, 4}) and seen
    # Refilled from the unsolved prompts: the epoch keeps its length, so max_steps is still reached.
    assert len(epoch2) == len(epoch1) == len(s)
    # Layout: each prompt repeated G times consecutively; chunks of per_chunk prompts repeated `repeat` times.
    assert len(epoch2) % (G * per_chunk * repeat) == 0
    for i in range(0, len(epoch2), G):
        assert len(set(epoch2[i : i + G])) == 1
    block = G * per_chunk
    for c in range(0, len(epoch2), block * repeat):
        assert epoch2[c : c + block] == epoch2[c + block : c + 2 * block]
    # Epoch 1 had every prompt (15 // 3 full chunks).
    assert set(epoch1) == set(range(15))


@pytest.mark.parametrize("epoch", [1.5, 2.0])
def test_npr_resume_after_refill(monkeypatch, tmp_path, epoch):
    monkeypatch.setenv("UNSLOTH_GRPO_NO_POSITIVE_RESAMPLING", "1")
    monkeypatch.setenv("UNSLOTH_GRPO_NPR_PASS_RATE", "0.5")

    def setup():
        t = _trainer(2)
        t.args = types.SimpleNamespace(should_save = True)
        t.state = types.SimpleNamespace(epoch = epoch)
        t._save_rng_state = lambda output_dir: None
        t._load_optimizer_and_scheduler = lambda checkpoint: None
        data, sampler = _repeat_sampler(8, 2, 2, 1, seed = 42)
        return t, data, R._unsloth_grpo_npr_sampler(t, sampler)

    t, data, sampler = setup()
    list(sampler)
    keys = R._unsloth_grpo_npr_row_keys([row for row in data for _ in range(2)])
    rewards = torch.tensor([[1.0, 0.0]] * 8 + [[0.0, 0.0]] * 8)
    R._unsloth_grpo_npr_record(t, "train", keys, rewards)
    current = list(sampler)
    assert set(current) == {4, 5, 6, 7}
    key = R._unsloth_grpo_npr_key(data[current[0]])
    R._unsloth_grpo_npr_record(t, "train", [key, key], rewards[:2])
    t._save_rng_state(tmp_path)
    following = list(sampler)
    assert current[0] not in following

    resumed, _, restored = setup()
    resumed._load_optimizer_and_scheduler(tmp_path)
    if epoch == 1.5:
        assert list(restored) == current
    assert list(restored) == following
    assert resumed._unsloth_npr_solved == t._unsloth_npr_solved
    assert resumed._unsloth_npr_stats == t._unsloth_npr_stats


def test_every_prompt_solved_falls_back_to_all(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GRPO_NO_POSITIVE_RESAMPLING", "1")
    data, s = _repeat_sampler(6, 2, 2, 1, seed = 3)
    t = _trainer(2)
    s = R._unsloth_grpo_npr_sampler(t, s)
    t._unsloth_npr_solved = {R._unsloth_grpo_npr_key(x) for x in data}
    with pytest.warns(UserWarning, match = "every prompt solved"):
        epoch = list(s)
    assert set(epoch) == set(range(6)) and len(epoch) == len(s)


def test_key_tells_apart_rows_sharing_a_prompt():
    PIL = pytest.importorskip("PIL.Image")
    red, blue = PIL.new("RGB", (4, 4), (255, 0, 0)), PIL.new("RGB", (4, 4), (0, 0, 255))
    prompt = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Colour?"}]}]
    k = R._unsloth_grpo_npr_key
    assert k({"prompt": prompt, "image": red}) != k({"prompt": prompt, "image": blue})
    assert k({"prompt": "q", "answer": "1"}) != k({"prompt": "q", "answer": "2"})
    # A fresh decode of the same image and TRL's singular -> list normalisation keep the key.
    same = PIL.new("RGB", (4, 4), (255, 0, 0))
    assert k({"prompt": prompt, "image": red}) == k({"prompt": prompt, "image": same})
    assert k({"prompt": prompt, "image": red}) == k(
        {"prompt": prompt, "image": red, "images": [red]}
    )
    assert k({"prompt": "q", "answer": "1"}) == k({"answer": "1", "prompt": "q"})


def test_nested_reward_columns_keep_unsolved_tasks_in_the_next_epoch(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GRPO_NO_POSITIVE_RESAMPLING", "1")
    from trl.trainer.utils import RepeatSampler

    data = [
        {"prompt": "q", "rubric": {"kind": "contains", "words": ["x"]}},
        {"prompt": "q", "rubric": {"kind": "contains", "words": ["y"]}},
        {"prompt": "other"},
    ]
    trainer = _trainer(2)
    sampler = RepeatSampler(data, mini_repeat_count = 2, batch_size = 1, repeat_count = 1, shuffle = False)
    sampler = R._unsloth_grpo_npr_sampler(trainer, sampler)
    keys = R._unsloth_grpo_npr_row_keys([data[i] for i in sampler])
    rewards = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    R._unsloth_grpo_npr_record(trainer, "train", keys, rewards)
    assert list(sampler) == [1, 1, 2, 2, 1, 1]
    key = R._unsloth_grpo_npr_key
    assert key(data[0]) == key({"prompt": "q", "rubric": {"words": ["x"], "kind": "contains"}})
    assert key({"prompt": "q", "answers": ["a"]}) != key({"prompt": "q", "answers": ["b"]})
    assert key({"prompt": "q", "answers": ["a"]}) != key({"prompt": "q", "answers": '["a"]'})


def test_unshuffled_sampler_is_filtered(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GRPO_NO_POSITIVE_RESAMPLING", "1")
    from trl.trainer.utils import RepeatSampler

    data = [{"prompt": f"q{i}"} for i in range(6)]
    s = RepeatSampler(data, mini_repeat_count = 2, batch_size = 2, repeat_count = 1, shuffle = False)
    t = _trainer(2)
    s = R._unsloth_grpo_npr_sampler(t, s)
    assert type(s).__name__ == "_UnslothNPRSampler"
    t._unsloth_npr_solved = {R._unsloth_grpo_npr_key(data[0])}
    epoch = list(s)
    assert 0 not in epoch and len(epoch) == len(s) == 12
    assert epoch[:4] == [1, 1, 2, 2]


def test_keys_taken_before_trl_edits_the_prompt(monkeypatch):
    # TRL rewrites prompts in place before scoring; the keys come from the untouched rows.
    monkeypatch.setenv("UNSLOTH_GRPO_NO_POSITIVE_RESAMPLING", "1")
    rows = [
        {"prompt": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "prefill"}]}
    ] * 2
    dataset_key = R._unsloth_grpo_npr_key(
        {"prompt": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "prefill"}]}
    )
    keys = R._unsloth_grpo_npr_row_keys(rows)
    rows[0]["prompt"].pop()  # assistant prefill handling
    t = _trainer(2)
    R._unsloth_grpo_npr_record(t, "train", keys, torch.tensor([[1.0, 0.0], [1.0, 0.0]]))
    assert t._unsloth_npr_solved == {dataset_key}
    monkeypatch.delenv("UNSLOTH_GRPO_NO_POSITIVE_RESAMPLING")
    assert R._unsloth_grpo_npr_row_keys(rows) is None


def test_refill_scans_the_dataset_once(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GRPO_NO_POSITIVE_RESAMPLING", "1")
    data, s = _repeat_sampler(1000, 2, 10, 1, seed = 4)
    t = _trainer(2)
    s = R._unsloth_grpo_npr_sampler(t, s)
    t._unsloth_npr_solved = {R._unsloth_grpo_npr_key(x) for x in data[1:]}
    calls = []
    real = R._unsloth_grpo_npr_key
    monkeypatch.setattr(R, "_unsloth_grpo_npr_key", lambda row: calls.append(1) or real(row))
    epoch = list(s)
    assert set(epoch) == {0} and len(epoch) == len(s) == 2000
    assert len(calls) <= 1000
    calls.clear()
    list(s)
    assert len(calls) == 0  # keys are cached per index


def test_pass_rate_accumulates_across_batches(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GRPO_NO_POSITIVE_RESAMPLING", "1")
    monkeypatch.setenv("UNSLOTH_GRPO_NPR_PASS_RATE", "0.75")
    t = _trainer(2)
    x = {"prompt": "p"}
    R._unsloth_grpo_npr_record(
        t, "train", R._unsloth_grpo_npr_row_keys([x, x]), torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    )  # 1 / 2
    assert not t._unsloth_npr_solved
    R._unsloth_grpo_npr_record(
        t, "train", R._unsloth_grpo_npr_row_keys([x, x]), torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    )  # 3 / 4
    assert t._unsloth_npr_solved == {R._unsloth_grpo_npr_key(x)}
    R._unsloth_grpo_npr_record(
        t, "eval", R._unsloth_grpo_npr_row_keys([x, x]), torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    )  # eval ignored
    assert t._unsloth_npr_stats[R._unsloth_grpo_npr_key(x)] == (3.0, 4.0)


def _trunc_trainer(rate, step = 0):
    t = types.SimpleNamespace(
        args = types.SimpleNamespace(max_completion_length = 256),
        state = types.SimpleNamespace(global_step = step),
    )
    t._metrics = {"train": defaultdict(list)}
    t._metrics["train"]["completions/clipped_ratio"].append(rate)
    return t


def test_truncation_warning(monkeypatch, caplog):
    monkeypatch.delenv("UNSLOTH_GRPO_TRUNCATION_WARN", raising = False)
    from unsloth_zoo.log import logger as zl

    zl.propagate = True
    with caplog.at_level(logging.WARNING):
        t = _trunc_trainer(0.25, 3)
        R._unsloth_grpo_truncation_warn(t, "train")
        assert "25% of completions hit max_completion_length" in caplog.text
        caplog.clear()
        t.state.global_step = 10
        R._unsloth_grpo_truncation_warn(t, "train")  # rate limited (< 50 steps)
        assert caplog.text == ""
        t.state.global_step = 60
        R._unsloth_grpo_truncation_warn(t, "train")
        assert "hit max_completion_length" in caplog.text
        caplog.clear()
        R._unsloth_grpo_truncation_warn(_trunc_trainer(0.05), "train")
        R._unsloth_grpo_truncation_warn(_trunc_trainer(0.5), "eval")
        monkeypatch.setenv("UNSLOTH_GRPO_TRUNCATION_WARN", "0")
        R._unsloth_grpo_truncation_warn(_trunc_trainer(0.9), "train")
        assert caplog.text == ""


def test_truncation_warning_all_masked(monkeypatch, caplog):
    monkeypatch.delenv("UNSLOTH_GRPO_TRUNCATION_WARN", raising = False)
    from unsloth_zoo.log import logger as zl

    zl.propagate = True
    with caplog.at_level(logging.WARNING):
        t = _trunc_trainer(1.0, 0)
        t.mask_truncated_completions = True
        R._unsloth_grpo_truncation_warn(t, "train")
        assert "learns nothing" in caplog.text
        assert "set mask_truncated_completions = False" in caplog.text
        assert "set mask_truncated_completions = True" not in caplog.text
        caplog.clear()
        for step in (1, 60, 500):
            t.state.global_step = step
            R._unsloth_grpo_truncation_warn(t, "train")
        assert caplog.text == ""
        t = _trunc_trainer(0.5, 0)
        t.args.mask_truncated_completions = True
        R._unsloth_grpo_truncation_warn(t, "train")
        assert "50% of completions hit max_completion_length" in caplog.text
        assert "set mask_truncated_completions = True" not in caplog.text
        caplog.clear()
        # Masking off: masking every row would zero the loss, so only advise a longer budget.
        R._unsloth_grpo_truncation_warn(_trunc_trainer(1.0), "train")
        assert "100% of completions" in caplog.text
        assert "raise max_completion_length." in caplog.text
        assert "set mask_truncated_completions = True" not in caplog.text
        assert "learns nothing" not in caplog.text
        caplog.clear()
        R._unsloth_grpo_truncation_warn(_trunc_trainer(0.99), "train")
        assert "set mask_truncated_completions = True" in caplog.text
        caplog.clear()
        # 255/256 rounds to 100% but is not fully clipped: masking is still useful advice.
        R._unsloth_grpo_truncation_warn(_trunc_trainer(255 / 256), "train")
        assert ">99% of completions" in caplog.text and "100%" not in caplog.text
        assert "set mask_truncated_completions = True" in caplog.text
        caplog.clear()
        monkeypatch.setenv("UNSLOTH_GRPO_TRUNCATION_WARN", "0")
        t = _trunc_trainer(1.0)
        t.mask_truncated_completions = True
        R._unsloth_grpo_truncation_warn(t, "train")
        assert caplog.text == ""


@pytest.mark.parametrize(
    "steps_per_generation, num_iterations, whole_step",
    [(4, 1, True), (8, 1, True), (2, 2, True), (2, 1, False), (3, 1, False)],
)
def test_truncation_warning_all_masked_generation_share(
    monkeypatch, caplog, steps_per_generation, num_iterations, whole_step
):
    # TRL generates every steps_per_generation * num_iterations micro-steps; with
    # gradient_accumulation_steps = 4 a shorter cycle lets other batches add gradient to the step.
    monkeypatch.delenv("UNSLOTH_GRPO_TRUNCATION_WARN", raising = False)
    from unsloth_zoo.log import logger as zl

    zl.propagate = True
    with caplog.at_level(logging.WARNING):
        t = _trunc_trainer(1.0, 0)
        t.args.gradient_accumulation_steps = 4
        t.args.steps_per_generation = steps_per_generation
        t.num_iterations = num_iterations
        t.mask_truncated_completions = True
        R._unsloth_grpo_truncation_warn(t, "train")
        assert ("this step learns nothing" in caplog.text) == whole_step
        assert ("this generation batch adds nothing to the step" in caplog.text) != whole_step


def test_pre_items_are_self_contained():
    # These are copied into the generated trainer: only names it defines may be used.
    for fn in (
        R._unsloth_grpo_npr_settings,
        R._unsloth_grpo_npr_key,
        R._unsloth_grpo_npr_record,
        R._unsloth_grpo_npr_sampler,
        R._unsloth_grpo_truncation_warn,
    ):
        src = inspect.getsource(fn)
        assert "_warn_once(" not in src and "logger.warning(" not in src.replace(
            "_unsloth_logger.warning(", ""
        )
