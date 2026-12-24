# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import gc
import json
import os
import shutil
import signal
import sys
import threading
import time
import weakref
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core.training import python_rewards, rewards, rl
from core.training.python_rewards import PythonRewardError, RewardWorker, make_python_reward_funcs
from routes.rewards import router
from utils.account_context import AccountContext, bind_account, reset_account

NOTEBOOK = (Path(__file__).parent / "fixtures" / "notebook_rewards" / "qwen25_gsm8k.py").read_text(
    "utf-8"
)
NOTEBOOK_FUNCS = (
    "xmlcount_reward_func",
    "soft_format_reward_func",
    "strict_format_reward_func",
    "int_reward_func",
    "correctness_reward_func",
)
GOOD = "<reasoning>\n48 + 24 = 72\n</reasoning>\n<answer>\n72\n</answer>\n"
TEXTS = [
    GOOD,
    "<reasoning>\nsome work\n</reasoning>\n<answer>\n73\n</answer>\n",
    "<reasoning>x</reasoning> <answer>72</answer>",
    "<reasoning>\nwork\n</reasoning>\n<answer>\n72\n</answer>\ntrailing text after",
    "The answer is 72.",
    "",
    "<answer>\nseventy-two\n</answer>",
    "<reasoning>\néè unicode ✓\n</reasoning>\n<answer>\n72\n</answer>\n",
]


def _python_md(
    name: str,
    code: str,
    entry: str = "reward",
) -> str:
    return f"---\nname: {name}\nkind: python\nentry: {entry}\ndescription: test\n---\n```python\n{code}```\n"


def _spec(
    name: str,
    code: str,
    entry: str = "reward",
) -> dict:
    return rewards.parse_reward_markdown(_python_md(name, code, entry))


@pytest.fixture
def worker_factory():
    # "full" skips the OS sandbox so these tests check the protocol, not the host they run on.
    started = []

    def make(specs, **kwargs):
        worker = RewardWorker(specs, mode = "full", **kwargs).start()
        started.append(worker)
        return worker

    yield make
    for worker in started:
        worker.close()


def test_a_closed_worker_is_not_kept_alive_by_its_atexit_hook():
    # Studio is long-lived: a hook per Try it worker would keep every closed worker and its code.
    specs = [_spec("one", "def reward(completions, **kw):\n    return [1.0]\n")]
    worker = RewardWorker(specs, mode = "full").start()
    worker.close()
    ref = weakref.ref(worker)
    del worker
    deadline = time.monotonic() + 5
    while ref() is not None and time.monotonic() < deadline:
        gc.collect()
        time.sleep(0.05)
    assert ref() is None


def test_python_reward_round_trips_through_markdown():
    spec = _spec(
        "counter", "def reward(completions, **kwargs):\n    return [1.0] * len(completions)\n"
    )
    assert spec["kind"] == "python" and spec["entry"] == "reward" and spec["rule"] is None
    again = rewards.parse_reward_markdown(rewards.render_reward_markdown(spec))
    assert again == spec


def test_unfenced_and_crlf_python_bodies_parse():
    raw = "---\r\nname: t\r\nkind: python\r\n---\r\ndef reward(completions, **kw):\r\n    return [0.0]\r\n"
    assert "def reward" in rewards.parse_reward_markdown(raw)["code"]


@pytest.mark.parametrize(
    "code, entry, message",
    [
        ("def reward(:\n", "reward", "syntax error"),
        ("import os\n", "reward", "named 'reward'"),
        ("def other(completions): return []\n", "reward", "named 'reward'"),
        ("def reward(c): return []\n", "not an identifier", "entry must be"),
        ("async def reward(completions): return []\n", "reward", "is async"),
    ],
)
def test_bad_python_rewards_are_refused(code, entry, message):
    with pytest.raises(rewards.RewardError, match = message):
        rewards.parse_reward_markdown(_python_md("t", code, entry))


def test_notebook_rewards_score_the_same_in_the_worker(worker_factory):
    specs = [_spec(name.replace("_", "-"), NOTEBOOK, name) for name in NOTEBOOK_FUNCS]
    worker = worker_factory(specs)
    namespace: dict = {}
    exec(compile(NOTEBOOK, "notebook", "exec"), namespace)
    prompts = [[{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]] * len(TEXTS)
    completions = [[{"role": "assistant", "content": t}] for t in TEXTS]
    answer = ["72"] * len(TEXTS)
    names = [s["name"] for s in specs]
    got = worker.score(names, prompts, completions, {"answer": answer})
    for spec, func in zip(specs, NOTEBOOK_FUNCS):
        expected = namespace[func](prompts = prompts, completions = completions, answer = answer)
        assert got[spec["name"]] == pytest.approx(expected), func


def test_notebook_correctness_scores_a_raw_gsm8k_answer(worker_factory):
    from datasets import Dataset

    raw = Dataset.from_list(
        [{"question": "q", "answer": "48 + 24 = <<48+24=72>>72 clips.\n#### 72"}]
    )
    row = rl.format_rl_dataset(raw, "grpo", keep_columns = ("*",))[0][0]
    specs = [
        _spec("correctness", NOTEBOOK, "correctness_reward_func"),
        _spec(
            "raw",
            "def reward(completions, answer_raw, **kw):\n    return [float(len(answer_raw[0]))]\n",
        ),
    ]
    got = make_python_reward_funcs(specs, worker_factory(specs))
    prompts, completions = [row["prompt"]], [[{"role": "assistant", "content": GOOD}]]
    kwargs = {"answer": [row["answer"]]}
    assert got[0](prompts = prompts, completions = completions, **kwargs) == [2.0]
    assert got[1](prompts = prompts, completions = completions, **kwargs) == [float(len(row["answer"]))]
    # A bare answer passes through, and a real answer_raw column is not replaced.
    worker = worker_factory(specs)
    assert worker.score(
        ["correctness", "raw"], prompts, completions, {"answer": ["72"], "answer_raw": ["abc"]}
    ) == {"correctness": [2.0], "raw": [3.0]}


def test_answer_raw_only_reaches_a_reward_that_takes_it(worker_factory):
    code = "def reward(prompts, completions, answer):\n    return [float(answer[0])]\n"
    specs = [_spec("strict", code)]
    worker = worker_factory(specs)
    completions = [[{"role": "assistant", "content": GOOD}]]
    got = worker.score(["strict"], [[]], completions, {"answer": ["x\n#### 72"]})
    assert got == {"strict": [72.0]}


def test_a_rendered_prompt_reaches_python_rewards_as_its_turns():
    from datasets import Dataset

    from core.training.rewards import PREFILL_COLUMN, PROMPT_TURNS_COLUMN

    class Tok:
        chat_template = "{% if enable_thinking is defined %}{% endif %}"

        def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
            return "".join(f"<{m['role']}>{m['content']}" for m in messages)

    turns = [{"role": "system", "content": "S"}, {"role": "user", "content": "2+2?"}]
    ds = Dataset.from_list([{"prompt": turns, "answer": "4"}])
    out, rendered = rl.render_grpo_prompts(ds, Tok(), False, keep_turns = True)
    assert rendered and isinstance(out[0]["prompt"], str)
    assert json.loads(out[0][PROMPT_TURNS_COLUMN]) == turns
    assert PROMPT_TURNS_COLUMN not in rl.render_grpo_prompts(ds, Tok(), False)[0].column_names

    seen = {}

    class Worker:
        def score(self, names, prompts, completions, kwargs):
            seen.update(prompts = prompts, completions = completions, kwargs = kwargs)
            return {names[0]: [1.0]}

    (fn,) = python_rewards.make_python_reward_funcs([{"name": "r"}], Worker())
    fn(
        prompts = [out[0]["prompt"]],
        completions = ["4"],
        answer = ["4"],
        **{PROMPT_TURNS_COLUMN: [turns], PREFILL_COLUMN: ["It is "]},
    )
    assert seen["prompts"] == [turns]
    assert seen["completions"] == [[{"role": "assistant", "content": "It is 4"}]]
    assert seen["kwargs"] == {"answer": ["4"]}
    # Arrow pads each message with every field another row's message has, as None.
    padded = [{**m, "tool_calls": None, "name": None} for m in turns]
    fn(prompts = ["x"], completions = ["4"], **{PROMPT_TURNS_COLUMN: [padded]})
    assert seen["prompts"] == [turns]
    fn(prompts = [padded], completions = [[{"role": "assistant", "content": "4"}]])
    assert seen["prompts"] == [turns]


def test_python_rewards_get_the_system_turn_a_folding_template_loses():
    # Gemma 2's template rejects a system turn, so training folds it into the user turn; Try it has
    # no model and keeps it. The rewards get the unfolded turns either way.
    from datasets import Dataset

    from core.training.rewards import PROMPT_TURNS_COLUMN

    class Gemma2:
        chat_template = "{% if enable_thinking is defined %}{% endif %}"

        def apply_chat_template(
            self,
            messages,
            tokenize = False,
            add_generation_prompt = False,
            **kw,
        ):
            if any(m["role"] == "system" for m in messages):
                raise ValueError("System role not supported")
            return "".join(f"<{m['role']}>{m['content']}" for m in messages)

    turns = [{"role": "system", "content": "S"}, {"role": "user", "content": "2+2?"}]
    ds = Dataset.from_list([{"prompt": turns, "answer": "4"}])
    folded = rl.fold_system_into_user(ds, keep_turns = True)
    assert folded[0]["prompt"] == [{"role": "user", "content": "S\n\n2+2?"}]
    for thinking in (False, None):  # rendered to text, and left as turns
        out, _ = rl.render_grpo_prompts(folded, Gemma2(), thinking, keep_turns = True)
        assert json.loads(out[0][PROMPT_TURNS_COLUMN]) == turns
    assert PROMPT_TURNS_COLUMN not in rl.fold_system_into_user(ds).column_names


def test_rendered_turns_drop_padded_tool_call_arguments():
    from datasets import Dataset

    from core.training.rewards import PROMPT_TURNS_COLUMN

    class Tok:
        chat_template = "{{ messages }}"

        def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
            return str(messages)

    tool = {
        "type": "function",
        "function": {
            "name": "add",
            "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}},
        },
    }

    def call(args):
        fn = {"name": "add", "arguments": args}
        calls = [{"type": "function", "function": fn}]
        return [{"role": "assistant", "content": "", "tool_calls": calls}]

    rows = [
        {"prompt": [{"role": "user", "content": "q"}, *call({"a": 1})], "tools": [tool]},
        {"prompt": [{"role": "user", "content": "q"}, *call({"b": 2})], "tools": [tool]},
    ]
    out, rendered = rl.render_grpo_prompts(Dataset.from_list(rows), Tok(), None, keep_turns = True)
    assert rendered
    seen = {}

    class Worker:
        def score(self, names, prompts, completions, kwargs):
            seen["prompts"] = prompts
            return {names[0]: [1.0]}

    (fn,) = python_rewards.make_python_reward_funcs([{"name": "r"}], Worker())
    turns = {PROMPT_TURNS_COLUMN: [out[0][PROMPT_TURNS_COLUMN]]}
    fn(prompts = [out[0]["prompt"]], completions = ["x"], **turns)
    args = seen["prompts"][0][-1]["tool_calls"][0]["function"]["arguments"]
    assert args == {"a": 1}


@pytest.mark.parametrize("fold", [True, False])
def test_a_null_written_in_json_tool_arguments_reaches_python_rewards(fold):
    from core.training.rewards import PROMPT_TURNS_COLUMN

    class Rows(list):
        def map(self, fn):
            return [fn(row) for row in self]

    params = {"type": "object", "properties": {"nick": {"type": "string"}}}
    fn = {"name": "f", "arguments": '{"nick": null}'}
    row = {
        "prompt": [{"role": "assistant", "content": "", "tool_calls": [{"function": fn}]}],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": params}}],
    }
    if fold:
        [out] = rl.fold_system_into_user(Rows([row]), keep_turns = True)
    else:
        out = rl.python_reward_columns(row, False)
    [turn] = json.loads(out[PROMPT_TURNS_COLUMN])
    assert turn["tool_calls"][0]["function"]["arguments"] == {"nick": None}


def test_superseded_previews_are_bounded_and_not_kept_warm(monkeypatch):
    release, started = threading.Event(), []

    class Slow:
        isolation = {}

        def __init__(self):
            self.closed = False
            started.append(self)

        def score_each(self, names, *_):
            release.wait(10)
            return {names[0]: [1.0]}, {}

        def close(self):
            self.closed = True

    monkeypatch.setattr(python_rewards, "_start_preview_worker", lambda specs, mode: Slow())
    monkeypatch.setattr(python_rewards, "_previews", {})

    def spec(n):
        return [{"name": "r", "entry": "reward", "code": f"# {n}"}]

    def run(n):
        python_rewards.preview_python_scores(spec(n), [[]], [[]], {}, owner = "acct")

    threads = [threading.Thread(target = run, args = (n,)) for n in range(2)]
    for t in threads:
        t.start()
        time.sleep(0.3)
    with pytest.raises(python_rewards.PythonRewardError, match = "still scoring"):
        run(2)
    release.set()
    for t in threads:
        t.join(10)
    assert len(started) == 2 and started[0].closed and not started[1].closed
    python_rewards._close_preview()


def test_resume_scores_with_the_stored_python_reward_code():
    from routes.training import _stored_reward_specs

    code = "def reward(**kw): ..."
    py = {"name": "len", "kind": "python", "entry": "reward", "code": code, "rule": None}
    stored = {"reward_specs": [py, {"name": "half", "kind": "python", "rule": None}]}
    assert _stored_reward_specs(stored) == {"len": py}


def test_python_rewards_get_the_row_tools_grpo_rendering_drops():
    from datasets import Dataset

    from core.training.rewards import TOOLS_COLUMN

    class Tok:
        chat_template = "{{ messages }}"

        def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
            return str(messages)

    tool = {"type": "function", "function": {"name": "add", "parameters": {"type": "object"}}}
    ds = Dataset.from_list([{"prompt": [{"role": "user", "content": "q"}], "tools": [tool]}])
    out, rendered = rl.render_grpo_prompts(ds, Tok(), None, keep_turns = True)
    assert rendered and "tools" not in out.column_names
    seen = {}

    class Worker:
        def score(self, names, prompts, completions, kwargs):
            seen.update(kwargs)
            return {names[0]: [1.0]}

    (fn,) = python_rewards.make_python_reward_funcs([{"name": "r"}], Worker())
    fn(prompts = [out[0]["prompt"]], completions = ["x"], **{TOOLS_COLUMN: [out[0][TOOLS_COLUMN]]})
    assert seen == {"tools": [[tool]]}


def test_reward_funcs_keep_spec_order_and_accept_plain_strings(tmp_path, monkeypatch):
    monkeypatch.setattr(rewards, "_user_root", lambda: tmp_path / "rewards")
    specs = [
        {
            **_spec(
                "py-len",
                "def reward(completions, **kw):\n    return [len(c[0]['content']) for c in completions]\n",
            ),
            "weight": 1.0,
        },
        {**rewards.get_reward("strict-xml-format"), "weight": 2.0},
    ]
    created = []

    def unstarted(python, mode):
        created.append(RewardWorker(python, mode = "full"))
        return created[-1]

    try:
        funcs = rl._reward_funcs(
            specs, unstarted, python_rewards.make_python_reward_funcs, rewards.make_reward_func
        )
        assert [f.__name__ for f in funcs] == ["py_len", "strict_xml_format"]
        # Thinking rendered into the prompt text makes TRL pass strings; the notebook shape still works.
        assert funcs[0](prompts = ["p"], completions = ["abc", ""]) == [3.0, 0.0]
    finally:
        for worker in created:
            worker.close()


def test_a_worker_cannot_be_started_twice(worker_factory):
    worker = worker_factory([_spec("t", "def reward(completions, **kw):\n    return []\n")])
    with pytest.raises(PythonRewardError, match = "already started"):
        worker.start()


def test_an_orphaned_worker_exits_when_the_host_goes_quiet(worker_factory):
    import time

    worker = worker_factory([_spec("t", "def reward(completions, **kw):\n    return []\n")])
    worker._closed.set()  # the host "dies": no more heartbeats
    # Past the idle loop's limit but short of the watchdog's, which would SIGKILL the group.
    stale = time.time() - 62
    os.utime(os.path.join(worker._workdir, "alive"), (stale, stale))
    worker._proc.wait(timeout = 10)
    assert worker._proc.returncode == 0


def test_columns_reach_the_reward_and_trainer_kwargs_do_not(worker_factory):
    code = (
        "def reward(completions, **kw):\n"
        "    assert sorted(kw) == ['level', 'prompts'], sorted(kw)\n"
        "    return [float(kw['level'][i]) + 1 for i in range(len(completions))]\n"
    )
    worker = worker_factory([_spec("cols", code)])
    scores = worker.score(
        ["cols"],
        [[{"role": "user", "content": "q"}]],
        [[{"role": "assistant", "content": "a"}]],
        {"level": [3], "trainer_state": object(), "completion_ids": [[1, 2]]},
    )
    assert scores["cols"] == [4.0]


def test_a_failing_reward_names_itself(worker_factory):
    worker = worker_factory(
        [_spec("boom", "def reward(completions, **kw):\n    raise KeyError('answer')\n")]
    )
    with pytest.raises(PythonRewardError, match = r"boom: KeyError: 'answer'"):
        worker.score(["boom"], [], [[{"content": "x"}]], {})


def test_wrong_number_of_scores_is_an_error(worker_factory):
    worker = worker_factory([_spec("short", "def reward(completions, **kw):\n    return [1.0]\n")])
    with pytest.raises(PythonRewardError, match = "returned 1 scores for 2 completions"):
        worker.score(["short"], [], [[{"content": "a"}], [{"content": "b"}]], {})


def test_nan_and_none_scores_become_none(worker_factory):
    code = "def reward(completions, **kw):\n    return [float('nan'), None, 1]\n"
    worker = worker_factory([_spec("odd", code)])
    assert worker.score(["odd"], [], [[{"content": ""}]] * 3, {})["odd"] == [None, None, 1.0]


def test_a_reward_can_define_a_dataclass_with_postponed_annotations(monkeypatch, tmp_path):
    from core.training import reward_worker_main as worker_main

    monkeypatch.setattr(sys, "modules", dict(sys.modules))
    code = (
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "@dataclass\n"
        "class Parsed:\n"
        "    value: float = 1.5\n"
        "def score(completions, **kwargs):\n"
        "    return [Parsed().value for _ in completions]\n"
    )
    spec = {"name": "my-reward", "code": code, "entry": "score"}
    funcs, errors = worker_main._load([spec], str(tmp_path))
    assert errors == {}
    assert worker_main._score(funcs["my-reward"], {"completions": ["a", "b"]}) == [1.5, 1.5]


def test_code_that_fails_to_load_stops_the_run_before_training():
    with pytest.raises(PythonRewardError, match = "bad-import: ModuleNotFoundError"):
        RewardWorker(
            [
                _spec(
                    "bad-import",
                    "import not_a_real_module_xyz\ndef reward(completions, **kw):\n    return []\n",
                )
            ],
            mode = "full",
        ).start()


def test_a_hanging_reward_times_out_and_the_worker_is_killed(worker_factory):
    code = "import time\ndef reward(completions, **kw):\n    time.sleep(60)\n"
    worker = worker_factory([_spec("slow", code)], batch_timeout = 2.0)
    with pytest.raises(PythonRewardError, match = "did not answer within 2 s"):
        worker.score(["slow"], [], [[{"content": ""}]], {})
    with pytest.raises(PythonRewardError, match = "not running"):
        worker.score(["slow"], [], [[{"content": ""}]], {})


def test_prints_do_not_block_the_worker(worker_factory):
    code = "def reward(completions, **kw):\n    print('x' * 1_000_000)\n    return [1.0] * len(completions)\n"
    worker = worker_factory([_spec("loud", code)])
    for _ in range(3):
        assert worker.score(["loud"], [], [[{"content": ""}]], {})["loud"] == [1.0]


def test_worker_files_are_removed_on_close(worker_factory):
    worker = worker_factory(
        [_spec("t", "def reward(completions, **kw):\n    return [0.0] * len(completions)\n")]
    )
    workdir = worker._workdir
    assert os.path.isdir(workdir)
    worker.close()
    assert not os.path.exists(workdir)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(rewards, "_user_root", lambda: tmp_path / "rewards")
    real = python_rewards.RewardWorker
    modes = []

    def worker(
        specs,
        *,
        mode = "auto",
        **kw,
    ):
        # The mode the preview asked for is recorded, then "full" so this runs on any host.
        modes.append(mode)
        return real(specs, mode = "full", **kw)

    monkeypatch.setattr(python_rewards, "RewardWorker", worker)
    app = FastAPI()
    app.include_router(router, prefix = "/api/rewards")
    app.dependency_overrides[get_current_subject] = lambda: "test"
    client = TestClient(app)
    client.worker_modes = modes
    yield client
    python_rewards._close_preview()


def test_import_and_preview_a_python_reward(client):
    md = _python_md("correctness", NOTEBOOK, "correctness_reward_func")
    created = client.post("/api/rewards", json = {"markdown": md})
    assert created.status_code == 201, created.text
    assert (
        created.json()["kind"] == "python"
        and "def correctness_reward_func" in created.json()["code"]
    )
    response = client.post(
        "/api/rewards/preview",
        json = {
            "rewards": [{"name": "correctness", "weight": 1.5}, {"name": "strict-xml-format"}],
            "completion": GOOD,
            "row": {"answer": "72", "question": "q"},
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert [s["score"] for s in body["scores"]] == [2.0, 0.5]
    assert body["total"] == 3.5
    assert body["isolation"] == {"backend": "none", "os_isolation": False}


def test_a_python_score_too_large_to_weight_fails_alone_in_the_preview(client):
    huge = _python_md("huge", "def reward(completions, **kw):\n    return [1e308]\n")
    response = client.post(
        "/api/rewards/preview",
        json = {
            "rewards": [{"markdown": huge, "weight": 10}, {"name": "strict-xml-format"}],
            "completion": GOOD,
            "python_reward_isolation": "auto",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    scores = {s["name"]: s for s in body["scores"]}
    assert scores["huge"]["weighted"] is None and "outside -1,000,000" in scores["huge"]["error"]
    assert body["total"] == 0.5


def test_a_broken_python_reward_fails_alone_in_the_preview(client):
    # One reward's error sits on its own chip; the rule and the working Python reward still score.
    boom = _python_md("boom", "def reward(completions, **kw):\n    return 1 / 0\n")
    broken_load = _python_md(
        "typo", "import no_such_module_xyz\n\ndef reward(completions, **kw):\n    return [1.0]\n"
    )
    payload = {
        "rewards": [
            {"name": "soft-xml-format"},
            {"markdown": boom},
            {"markdown": _python_md("one", ONE)},
            {"markdown": broken_load},
        ],
        "completion": "<answer>x</answer>",
        "python_reward_isolation": "auto",
    }
    response = client.post("/api/rewards/preview", json = payload)
    assert response.status_code == 200, response.text
    scores = {s["name"]: s for s in response.json()["scores"]}
    assert scores["soft-xml-format"]["score"] == 0.5 and scores["soft-xml-format"]["error"] is None
    assert scores["one"]["score"] == 1.0 and scores["one"]["error"] is None
    assert scores["boom"]["score"] is None and "ZeroDivisionError" in scores["boom"]["error"]
    assert scores["typo"]["score"] is None and "no_such_module_xyz" in scores["typo"]["error"]
    assert response.json()["total"] == 1.5


def _preview_as(client, account_id, payload):
    async def subject():
        # Async, as the real dependency is: the binding has to reach the route's thread.
        bind_account(AccountContext(account_id, "same-name"))
        return "same-name"

    client.app.dependency_overrides[get_current_subject] = subject
    response = client.post("/api/rewards/preview", json = payload)
    assert response.status_code == 200, response.text
    return response.json()["scores"][0]["score"]


def test_a_warm_preview_worker_is_not_shared_across_accounts(client):
    # Module state survives between previews of one account; another account gets a fresh
    # worker, even under the same username (a deleted and re-created user).
    md = _python_md(
        "calls",
        "seen = []\n\n"
        "def reward(completions, **kw):\n"
        "    seen.append(1)\n"
        "    return [float(len(seen))] * len(completions)\n",
    )
    payload = {"rewards": [{"markdown": md}], "completion": "x"}
    scores = [_preview_as(client, a, payload) for a in ("acct-a", "acct-a", "acct-b")]
    assert scores == [1.0, 2.0, 1.0]


def test_another_accounts_preview_does_not_close_a_worker_mid_score(client):
    slow = _python_md(
        "slow",
        "import time\n\ndef reward(completions, **kw):\n"
        "    time.sleep(3)\n    return [1.0] * len(completions)\n",
    )
    fast = _python_md(
        "fast", "def reward(completions, **kw):\n    return [2.0] * len(completions)\n"
    )
    first = {}
    thread = threading.Thread(
        target = lambda: first.update(
            score = _preview_as(
                client, "acct-a", {"rewards": [{"markdown": slow}], "completion": "x"}
            )
        )
    )
    thread.start()
    time.sleep(1.5)
    assert (
        _preview_as(client, "acct-b", {"rewards": [{"markdown": fast}], "completion": "x"}) == 2.0
    )
    thread.join(30)
    assert first == {"score": 1.0}


def test_a_preview_row_keeps_its_value_types(client):
    md = _python_md(
        "typed",
        "def reward(completions, level, meta, **kw):\n"
        "    return [float(level[0] + meta[0]['bonus'])] * len(completions)\n",
    )
    payload = {
        "rewards": [{"markdown": md}],
        "completion": "x",
        "row": {"question": "q", "level": 3, "meta": {"bonus": 2}},
    }
    assert _preview_as(client, "acct-a", payload) == 5.0


_MISSING = object()


@pytest.mark.parametrize("rendered", [False, True])
@pytest.mark.parametrize("column", ["answer", "cell"])
@pytest.mark.parametrize(
    "value",
    [
        pytest.param("72", id = "str"),
        pytest.param("", id = "empty"),
        pytest.param(None, id = "none"),
        pytest.param(True, id = "bool"),
        pytest.param(5, id = "int"),
        pytest.param(2.5, id = "float"),
        pytest.param([1, 2], id = "list"),
        pytest.param({"x": 1}, id = "object"),
        pytest.param(_MISSING, id = "missing"),
    ],
)
def test_try_it_gives_python_rewards_the_inputs_training_does(monkeypatch, value, column, rendered):
    from datasets import Dataset

    class Tok:
        # enable_thinking makes render_grpo_prompts render the prompt to text, as for Qwen3.
        chat_template = "{% if enable_thinking is defined %}{% endif %}" if rendered else ""

        def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
            return "".join(f"<{m['role']}>{m['content']}" for m in messages)

    seen = []

    class Worker:
        isolation = {}

        def score(self, names, prompts, completions, kwargs):
            seen.append((prompts, completions, kwargs))
            return {names[0]: [1.0]}

        def score_each(self, names, prompts, completions, kwargs):
            seen.append((prompts, completions, kwargs))
            return {names[0]: [1.0]}, {}

        def close(self):
            pass

    raw = {"question": "q", "answer": "7", "cell": "7"}
    if value is _MISSING:
        del raw[column]
    else:
        raw[column] = value
    specs = [{"name": "r", "kind": "python", "entry": "reward", "code": "# r"}]
    mapping = {"question": "prompt"}
    system = "be brief"
    completion = [[{"role": "assistant", "content": "7"}]]

    # Training: the dataset through format_rl_dataset and render_grpo_prompts, then TRL's call.
    shaped, _ = rl.format_rl_dataset(
        Dataset.from_list([raw]),
        "grpo",
        mapping,
        rl.reward_keep_columns(specs),
        system_prompt = system,
    )
    shaped, _ = rl.render_grpo_prompts(shaped, Tok(), False, keep_turns = True)
    row = shaped[0]
    (fn,) = python_rewards.make_python_reward_funcs(specs, Worker())
    fn(prompts = [row.pop("prompt")], completions = completion, **{k: [v] for k, v in row.items()})

    # Try it: the dataset preview's row as JSON, through the preview route's path.
    monkeypatch.setattr(python_rewards, "_start_preview_worker", lambda specs, mode: Worker())
    monkeypatch.setattr(python_rewards, "_previews", {})
    preview_row = json.loads(json.dumps(Dataset.from_list([raw])[0]))
    prompts, kwargs = rl.grpo_reward_inputs(preview_row, specs, mapping, system)
    python_rewards.preview_python_scores(specs, prompts, completion, kwargs, owner = "acct")
    python_rewards._close_preview()

    trained, previewed = seen
    assert previewed == trained


def test_neither_try_it_nor_training_gives_a_reward_the_rows_template_kwargs():
    from datasets import Dataset

    row = {"question": "q", "answer": "7", "chat_template_kwargs": {"enable_thinking": True}}
    specs = [{"kind": "python"}]
    shaped, _ = rl.format_rl_dataset(
        Dataset.from_list([row]), "grpo", None, rl.reward_keep_columns(specs)
    )

    class Tok:
        chat_template = "{{ enable_thinking }}"

        def apply_chat_template(self, messages, **_kw):
            return str(messages)

    trained, _ = rl.render_grpo_prompts(shaped, Tok(), None)
    assert "chat_template_kwargs" not in trained.column_names
    assert "chat_template_kwargs" not in rl.grpo_reward_inputs(row, specs)[1]


ONE = "def reward(completions, **kw):\n    return [1.0] * len(completions)\n"


def test_a_python_preview_needs_the_os_sandbox_unless_opted_out(client):
    md = _python_md("one", ONE)
    payload = {"rewards": [{"markdown": md}], "completion": "x"}
    _preview_as(client, "acct-a", payload)
    _preview_as(client, "acct-a", {**payload, "python_reward_isolation": "auto"})
    assert client.worker_modes == ["required", "auto"]


# What a stock Colab VM reports: os_sandbox's own wording, written for the chat tools.
COLAB_REASON = (
    "OS_ISOLATION_UNAVAILABLE: the bubblewrap live probe could not run: SandboxUnavailableError: "
    "bubblewrap (bwrap) is not installed on this host"
)
COLAB_REMEDIATION = (
    "bubblewrap (bwrap) is not installed. To isolate tool calls, run `sudo apt-get install -y "
    "bubblewrap`; Unsloth picks it up within a minute, no restart needed. Python and Terminal "
    "still run, with software safeguards only and no OS isolation."
)


def test_a_python_preview_without_the_os_sandbox_keeps_the_rule_scores(client, monkeypatch):
    from core.inference.os_sandbox import SandboxUnavailableError

    class NoSandbox:
        def __init__(self, specs, **kw):
            pass

        def start(self):
            raise SandboxUnavailableError(COLAB_REASON, remediation = COLAB_REMEDIATION)

    monkeypatch.setattr(python_rewards, "RewardWorker", NoSandbox)
    md = _python_md("one", ONE)
    response = client.post(
        "/api/rewards/preview",
        json = {
            "rewards": [{"name": "soft-xml-format"}, {"markdown": md}],
            "completion": "<answer>x</answer>",
        },
    )
    assert response.status_code == 200, response.text
    rule, python = response.json()["scores"]
    assert rule["score"] == 0.5 and rule["error"] is None
    assert python["score"] is None
    assert python["error"] == python_rewards.sandbox_refusal(COLAB_REASON, COLAB_REMEDIATION)


def test_try_it_start_and_training_refuse_in_the_same_plain_words(monkeypatch):
    from core.inference import os_sandbox

    text = python_rewards.sandbox_refusal(COLAB_REASON, COLAB_REMEDIATION)
    assert "OS_ISOLATION_UNAVAILABLE" not in text and "Error:" not in text
    assert text.count("not installed") == 1
    assert "still run" not in text and "tool calls" not in text and "within a minute" not in text
    assert "sudo apt-get install -y bubblewrap`, then try again." in text
    assert 'grpo_python_reward_isolation: "auto"' in text
    # The OS sandbox confines files and processes; neither mode confines the network.
    assert "using the network" not in text and "Neither setting limits the network." in text

    monkeypatch.setattr(
        os_sandbox,
        "capability_snapshot",
        lambda **kw: os_sandbox.SandboxCapability(
            backend = "bubblewrap",
            available = False,
            reason = COLAB_REASON,
            remediation = COLAB_REMEDIATION,
        ),
    )
    assert python_rewards.python_isolation_refusal("required") == text
    assert python_rewards.python_isolation_refusal("auto") is None
    specs = [{**_spec("py-len", LEN_REWARD), "weight": 1.0}]
    with pytest.raises(PythonRewardError) as err:
        rl._reward_funcs(
            specs, RewardWorker, python_rewards.make_python_reward_funcs, rewards.make_reward_func
        )
    assert str(err.value) == text


def test_a_refusal_without_remediation_drops_the_internal_codes():
    text = python_rewards.sandbox_refusal(
        "OS_ISOLATION_UNAVAILABLE: probe failed: SandboxUnavailableError: no user namespaces"
    )
    assert "No user namespaces." in text and "OS_ISOLATION" not in text and "Error" not in text


def _os_sandbox_available() -> bool:
    import sys

    from core.inference import os_sandbox
    try:
        return os_sandbox.capability_snapshot(
            execution_kind = "python", selected_executable = sys.executable
        ).available
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(
    os.environ.get("UNSLOTH_TEST_OS_SANDBOX") != "1" or not _os_sandbox_available(),
    reason = "set UNSLOTH_TEST_OS_SANDBOX=1 on a host with OS isolation (MXC, Landlock, Seatbelt)",
)
def test_rewards_run_os_isolated_and_cannot_read_home():
    secret = Path.home() / "unsloth-reward-sandbox-probe.txt"
    secret.write_text("host secret", "utf-8")
    code = (
        "def reward(completions, **kw):\n"
        "    try:\n"
        f"        open({str(secret)!r}).read()\n"
        "        return [1.0]\n"
        "    except OSError:\n"
        "        return [0.0]\n"
    )
    from core.inference.os_sandbox import SandboxUnavailableError

    try:
        worker = RewardWorker([_spec("probe", code)], mode = "required").start()
    except SandboxUnavailableError as exc:
        secret.unlink()
        pytest.skip(f"no OS isolation for this test process: {exc}")
    try:
        assert worker.isolation["os_isolation"] is True
        assert worker.score(["probe"], [], [[{"content": ""}]], {})["probe"] == [0.0]
    finally:
        worker.close()
        secret.unlink()


def test_python_rewards_keep_every_dataset_column():
    from datasets import Dataset

    raw = Dataset.from_list([{"question": "q", "solution": "72", "level": 3, "board": "x"}])
    shaped, _ = rl.format_rl_dataset(
        raw, "grpo", {"question": "prompt", "solution": "answer"}, keep_columns = ("*",)
    )
    assert sorted(shaped.column_names) == [
        "answer",
        "board",
        "level",
        "prompt",
        "question",
        "solution",
    ]


def test_kept_columns_skip_the_schema_keys_trl_reinterprets():
    from datasets import Dataset

    turns = [{"role": "user", "content": "q"}]
    raw = Dataset.from_list([{"messages": turns, "completion": "c", "label": True, "level": 3}])
    shaped, _ = rl.format_rl_dataset(raw, "grpo", {"messages": "prompt"}, keep_columns = ("*",))
    assert sorted(shaped.column_names) == ["answer", "level", "prompt"]


@pytest.fixture
def as_managed_account():
    token = bind_account(AccountContext(account_id = "alice", username = "alice", role = "user"))
    yield
    reset_account(token)


_READS = (
    "import json, os\n"
    "def reward(completions, **kw):\n"
    "    def readable(path):\n"
    "        try:\n"
    "            with open(path) as f:\n"
    "                return bool(f.read())\n"
    "        except OSError:\n"
    "            return False\n"
    "    with open('paths.json') as f:\n"
    "        paths = json.load(f)\n"
    "    with open('seen.json', 'w') as f:\n"
    "        json.dump([readable(p) for p in paths], f)\n"
    "    return [1.0]\n"
)


@pytest.mark.parametrize("mode", ["required", "auto"])
def test_a_managed_accounts_reward_is_confined_to_its_workspace(
    as_managed_account, tmp_path, monkeypatch, mode
):
    from core.inference.tool_confinement import ToolConfinementUnavailable
    from utils.paths import storage_roots

    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
    try:
        assert python_rewards._account_confinement() is not None
    except ToolConfinementUnavailable as exc:
        pytest.skip(str(exc))
    assert python_rewards.python_isolation_refusal(mode) is None
    own = storage_roots.workspace_root() / "own.txt"
    own.parent.mkdir(parents = True, exist_ok = True)
    own.write_text("mine")
    owners = storage_roots.studio_root() / "auth" / "auth.db"
    owners.parent.mkdir(parents = True, exist_ok = True)
    owners.write_text("secret")
    worker = RewardWorker([_spec("t", _READS)], mode = mode).start()
    try:
        workdir = Path(worker._workdir)
        assert workdir.parent == Path(os.path.realpath(storage_roots.tmp_root()))
        (workdir / "paths.json").write_text(json.dumps([str(own), str(owners)]))
        assert worker.score(["t"], ["p"], ["c"], {}) == {"t": [1.0]}
        assert json.loads((workdir / "seen.json").read_text()) == [True, False]
        assert worker.isolation["os_isolation"] is True
    finally:
        worker.close()
    assert not workdir.exists()


@pytest.mark.parametrize("mode", ["required", "auto"])
def test_a_managed_account_is_refused_where_the_host_cannot_confine_it(
    as_managed_account, monkeypatch, mode
):
    from core.inference import tool_confinement

    monkeypatch.delenv("UNSLOTH_STUDIO_ALLOW_UNCONFINED_TOOLS", raising = False)
    monkeypatch.setattr(tool_confinement, "_linux_confinement", lambda _site: None)
    monkeypatch.setattr(tool_confinement, "_macos_confinement", lambda _site: None)
    assert "unavailable for this account" in python_rewards.python_isolation_refusal(mode)
    worker = RewardWorker([_spec("t", _READS)], mode = mode)
    with pytest.raises(PythonRewardError, match = "unavailable for this account"):
        worker.start()
    assert worker._workdir is None


def test_a_preview_row_can_carry_a_wide_dataset(client):
    md = _python_md("wide", "def reward(completions, c99, **kw):\n    return [float(c99[0])]\n")
    row = {"prompt": "q", **{f"c{i}": i for i in range(100)}}
    payload = {"rewards": [{"markdown": md}], "completion": "x", "row": row}
    assert _preview_as(client, "acct-a", payload) == 99.0


def test_a_rule_can_compare_to_the_column_mapped_as_answer():
    from datasets import Dataset

    raw = Dataset.from_list([{"question": "q", "solution": "72"}])
    shaped, _ = rl.format_rl_dataset(
        raw, "grpo", {"question": "prompt", "solution": "answer"}, keep_columns = ("solution",)
    )
    assert shaped[0]["solution"] == "72"
    assert shaped[0]["answer"] == "72"


@pytest.fixture
def no_os_sandbox(monkeypatch):
    # Stands in for a Linux host without bubblewrap (stock Colab, most containers), on any runner.
    from core.inference import os_sandbox
    monkeypatch.setattr(
        os_sandbox,
        "capability_snapshot",
        lambda **kw: os_sandbox.SandboxCapability(
            backend = "bubblewrap",
            available = False,
            reason = "bubblewrap is not installed",
            remediation = f"Install bubblewrap. {os_sandbox._FALLBACK_NOTE}",
        ),
    )


LEN_REWARD = (
    "def reward(completions, **kw):\n    return [len(c[0]['content']) for c in completions]\n"
)


def test_a_training_run_refuses_python_rewards_without_the_os_sandbox(no_os_sandbox):
    specs = [{**_spec("py-len", LEN_REWARD), "weight": 1.0}]
    with pytest.raises(PythonRewardError, match = "need the OS sandbox") as err:
        rl._reward_funcs(
            specs, RewardWorker, python_rewards.make_python_reward_funcs, rewards.make_reward_func
        )
    assert "Install bubblewrap." in str(err.value)
    assert '"auto"' in str(err.value)
    assert "still run" not in str(err.value)


def test_opting_into_software_safeguards_runs_and_reports_it(no_os_sandbox):
    specs = [{**_spec("py-len", LEN_REWARD), "weight": 1.0}]
    isolation, created = {}, []

    def tracked(python, mode):
        created.append(RewardWorker(python, mode = mode))
        return created[-1]

    funcs = rl._reward_funcs(
        specs,
        tracked,
        python_rewards.make_python_reward_funcs,
        rewards.make_reward_func,
        mode = "auto",
        isolation = isolation,
    )
    try:
        assert funcs[0](prompts = ["p"], completions = ["abc"]) == [3.0]
    finally:
        for worker in created:
            worker.close()
    assert isolation == {"backend": "software-safeguards", "os_isolation": False}
    metrics = rl.with_reward_isolation({"reward": 1.0}, isolation)
    assert metrics[rl.REWARD_ISOLATION_METRIC] == 0.0
    # A summary log with no RL keys stays empty rather than becoming an isolation-only point.
    assert rl.with_reward_isolation(None, isolation) is None
    assert rl.with_reward_isolation({"reward": 1.0}, None) == {"reward": 1.0}


def test_worker_log_stops_growing_at_its_cap(tmp_path):
    from core.training.reward_worker_main import _BoundedLog

    path = tmp_path / "worker.log"
    log = _BoundedLog(str(path), 10)
    assert log.write("x" * 25) == 25
    assert log.write("more") == 4
    log.flush()
    text = path.read_text("utf-8")
    assert text.startswith("x" * 10 + "\n[worker.log is full")
    assert "more" not in text


@pytest.mark.skipif(os.name == "nt", reason = "rlimits are POSIX")
def test_reward_workers_start_under_file_size_and_descriptor_limits():
    import subprocess
    import sys

    probe = (
        "import resource\n"
        "print(resource.getrlimit(resource.RLIMIT_FSIZE)[0], resource.getrlimit(resource.RLIMIT_NOFILE)[0])\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe],
        preexec_fn = python_rewards._reward_worker_preexec,
        capture_output = True,
        text = True,
        check = True,
    ).stdout.split()
    assert int(out[0]) == python_rewards.REWARD_FSIZE_BYTES
    assert int(out[1]) <= python_rewards.REWARD_NOFILE


@pytest.mark.skipif(os.name == "nt", reason = "rlimits are POSIX")
@pytest.mark.parametrize(
    "value, expected", [("4321", 4321), ("not-a-number", python_rewards.REWARD_NPROC)]
)
def test_reward_workers_honour_the_sandbox_process_cap_override(monkeypatch, value, expected):
    import subprocess

    monkeypatch.setenv("UNSLOTH_STUDIO_SANDBOX_NPROC", value)
    resource = pytest.importorskip("resource")
    hard = resource.getrlimit(resource.RLIMIT_NPROC)[1]
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import resource; print(resource.getrlimit(resource.RLIMIT_NPROC)[0])",
        ],
        preexec_fn = python_rewards._reward_worker_preexec,
        capture_output = True,
        text = True,
        check = True,
    )
    assert int(out.stdout) == (expected if hard == resource.RLIM_INFINITY else min(expected, hard))


def test_a_preview_prompt_has_the_turns_training_gives_the_reward(client):
    # Training hands rewards the formatted prompt: the row's own turns, the system prompt first.
    md = _python_md(
        "roles",
        "def reward(prompts, completions, **kw):\n"
        "    return [float(len(prompts[0]) * 10 + (prompts[0][0]['role'] == 'system'))]\n",
    )
    turns = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    payload = {
        "rewards": [{"markdown": md}],
        "completion": "x",
        "row": {"question": turns, "answer": "a"},
        "system_prompt": "be brief",
    }
    trained = rl.format_rl_dataset(
        __import__("datasets").Dataset.from_list([{"question": turns, "answer": "a"}]),
        "grpo",
        system_prompt = "be brief",
    )[0][0]["prompt"]
    assert _preview_as(client, "acct-a", payload) == len(trained) * 10 + 1 == 31


def test_start_refuses_python_rewards_before_the_model_loads(monkeypatch):
    # The admit step runs before any worker or model load; the refusal used to come ~2 min later.
    import asyncio
    from types import SimpleNamespace

    from fastapi import HTTPException

    import routes.training as training_routes
    import utils.hardware as hardware
    from core.training import rewards
    from models.training import TrainingStartRequest

    monkeypatch.setattr(hardware, "ensure_hardware_detected", lambda: None)
    monkeypatch.setattr(hardware.hardware, "DEVICE", hardware.hardware.DeviceType.CUDA)
    for name in (
        "_reject_untrainable_model_request",
        "_refuse_preference_objective_on_vision_model",
        "_refuse_rl_on_text_diffusion_model",
        "_preflight_hf_dataset_request",
        "_refuse_unauthorized_cached_dataset",
    ):
        monkeypatch.setattr(
            training_routes, name, lambda *a, **k: SimpleNamespace(cached_model_pin = None)
        )
    monkeypatch.setattr(rewards, "get_reward", lambda name: {"name": name, "kind": "python"})
    monkeypatch.setattr(python_rewards, "python_isolation_refusal", lambda mode: f"no ({mode})")
    request = TrainingStartRequest(
        model_name = "public/model",
        hf_dataset = "user/data",
        training_type = "LoRA/QLoRA",
        format_type = "auto",
        objective = "grpo",
        grpo_rewards = [{"name": "mine", "weight": 1.0}],
        grpo_python_reward_isolation = "required",
    )
    with pytest.raises(HTTPException) as refused:
        asyncio.run(training_routes._admit_training_request(request, "subject", False))
    assert (refused.value.status_code, refused.value.detail) == (400, "no (required)")


def test_isolation_status_route_reports_what_start_would_say(client, monkeypatch):
    monkeypatch.setattr(python_rewards, "python_isolation_refusal", lambda mode: f"no ({mode})")
    assert client.get("/api/rewards/python-isolation").json() == {"refusal": "no (required)"}
    assert client.get("/api/rewards/python-isolation?mode=auto").json() == {"refusal": "no (auto)"}


def test_a_reward_can_read_its_helpers_source(worker_factory):
    code = (
        "import inspect\n\n"
        "def helper():\n    return 1\n\n"
        "SOURCE = inspect.getsource(helper)\n\n"
        "def reward(completions, **kw):\n"
        "    return [float(SOURCE.startswith('def helper')) for _ in completions]\n"
    )
    worker = worker_factory([_spec("source", code)])
    assert worker.score(["source"], [], [[{"content": "x"}]], {}) == {"source": [1.0]}


def test_a_reward_can_use_its_own_helper_in_a_spawned_pool(worker_factory):
    code = (
        "import multiprocessing\n"
        "from concurrent.futures import ProcessPoolExecutor\n\n"
        "def helper(text):\n    return float(len(text))\n\n"
        "def reward(completions, **kw):\n"
        "    spawn = multiprocessing.get_context('spawn')\n"
        "    with ProcessPoolExecutor(1, mp_context = spawn) as pool:\n"
        "        return list(pool.map(helper, [c[0]['content'] for c in completions]))\n"
    )
    worker = worker_factory([_spec("my-pool", code)])
    assert worker.score(["my-pool"], [], [[{"content": "abc"}]], {}) == {"my-pool": [3.0]}


@pytest.mark.skipif(os.name == "nt", reason = "process groups are POSIX")
def test_closing_a_worker_kills_what_its_rewards_started(worker_factory):
    # A reward that starts a child and returns: the worker exits cleanly, the child must not.
    code = (
        "import subprocess\n\n"
        "def reward(completions, **kw):\n"
        "    child = subprocess.Popen(['sleep', '300'])\n"
        "    with open('child.pid', 'w') as f:\n"
        "        f.write(str(child.pid))\n"
        "    return [1.0]\n"
    )
    worker = worker_factory([_spec("spawner", code)])
    worker.score(["spawner"], [], [[{"content": "x"}]], {})
    pid = int(Path(worker._workdir, "child.pid").read_text())
    os.kill(pid, 0)
    worker.close()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        os.kill(pid, signal.SIGKILL)
        pytest.fail("the reward's child outlived its worker")


class _FakeJob:
    def __init__(self):
        self.calls = []

    def terminate(self):
        self.calls.append("terminate")
        return True

    def close(self):
        self.calls.append("close")


def test_closing_a_worker_ends_its_windows_job(worker_factory, monkeypatch):
    # Windows: the job is what reaches a reward's children once the worker itself has exited.
    job = _FakeJob()
    monkeypatch.setattr(python_rewards, "_windows_job", lambda proc: job)
    worker = worker_factory([_spec("one", "def reward(completions, **kw):\n    return [1.0]\n")])
    worker.score(["one"], [], [[{"content": "x"}]], {})
    worker.close()
    assert job.calls == ["terminate", "close"]


def test_the_windows_job_is_closed_even_if_terminating_it_fails():
    class _Stuck(_FakeJob):
        def terminate(self):
            raise OSError("access denied")

    job = _Stuck()
    python_rewards._kill_group(None, job)
    assert job.calls == ["close"]


def test_reward_code_waits_until_the_worker_is_in_its_job(worker_factory, monkeypatch):
    # A reward that starts a child at import must start it inside the job, so the setup the
    # worker loads rewards from is only written after the job holds the worker.
    seen = {}

    def capture(proc):
        workdir = Path(proc.args[-1]).parent
        assert (workdir / "worker.py").exists()
        seen["setup_written"] = (workdir / "rewards.json").exists()
        return None

    monkeypatch.setattr(python_rewards, "_windows_job", capture)
    worker = worker_factory([_spec("one", "def reward(completions, **kw):\n    return [1.0]\n")])
    assert worker.score(["one"], [], [[{"content": "x"}]], {})["one"] == [1.0]
    assert seen == {"setup_written": False}


def test_without_a_windows_job_close_kills_the_tree_before_the_worker_exits(monkeypatch, tmp_path):
    calls = []

    class _Proc:
        pid = 4321

        def wait(self, timeout = None):
            calls.append("wait")
            return 0

    monkeypatch.setattr(python_rewards, "_kill_tree", lambda proc: calls.append("kill_tree"))
    monkeypatch.setattr(python_rewards.os, "name", "nt")
    worker = RewardWorker([_spec("one", "def reward(completions, **kw):\n    return [1.0]\n")])
    worker._proc, worker._workdir = _Proc(), str(tmp_path / "w")
    os.makedirs(worker._workdir)
    worker.close()
    assert calls == ["kill_tree"]


def test_the_worker_bounds_scores_like_rule_rewards():
    from core.training import reward_worker_main
    assert reward_worker_main.MAX_SCORE == rewards.MAX_SCORE


@pytest.mark.parametrize("value", ["1e308", "float('inf')", "-float('inf')"])
def test_training_refuses_a_python_score_past_the_bound(worker_factory, value):
    huge = _spec("huge", f"def reward(completions, **kw):\n    return [{value}]\n")
    worker = worker_factory([huge])
    with pytest.raises(PythonRewardError, match = "outside -1,000,000 to 1,000,000"):
        worker.score(["huge"], [], [[{"content": "x"}]], {})


def test_a_reward_that_edits_its_inputs_does_not_change_the_next_ones(worker_factory):
    vandal = (
        "def reward(completions, prompts, **kw):\n"
        "    completions[0][0]['content'] = 'changed'\n"
        "    prompts[0][0]['content'] = 'changed'\n"
        "    kw['answer'][0] = 'changed'\n"
        "    return [0.0]\n"
    )
    reader = (
        "def reward(completions, prompts, answer, **kw):\n"
        "    seen = (completions[0][0]['content'], prompts[0][0]['content'], answer[0])\n"
        "    return [1.0 if seen == ('x', 'q', 'a') else -1.0]\n"
    )
    worker = worker_factory([_spec("a-vandal", vandal), _spec("b-reader", reader)])
    scores = worker.score(
        ["a-vandal", "b-reader"],
        [[{"role": "user", "content": "q"}]],
        [[{"role": "assistant", "content": "x"}]],
        {"answer": ["a"]},
    )
    assert scores["b-reader"] == [1.0]


class _RecordingKernel:
    def __init__(self):
        self.calls = []

    def SetInformationJobObject(self, handle, info_class, info_ref, size):
        info = info_ref._obj
        self.calls.append(
            (
                handle,
                info_class,
                info.BasicLimitInformation.LimitFlags,
                info.ProcessMemoryLimit,
                info.JobMemoryLimit,
            )
        )
        return 1


def test_the_windows_reward_job_carries_the_memory_limit(monkeypatch):
    # Windows has no RLIMIT_AS; the job's per-process memory limit stands in for it.
    import types

    from core.inference import tools

    kernel32 = _RecordingKernel()
    job = types.SimpleNamespace(_kernel32 = kernel32, _handle = 77)
    monkeypatch.setattr(python_rewards, "os", types.SimpleNamespace(name = "nt"))
    monkeypatch.setattr(tools, "_windows_job_capture", lambda proc: job)
    monkeypatch.setattr(python_rewards, "_reward_as_bytes", 8 * 1024**3)
    assert python_rewards._windows_job(object()) is job
    # Per process and for the job as a whole, so a reward's children can't add up past it.
    flags = python_rewards._JOB_OBJECT_LIMIT_PROCESS_MEMORY | 0x200 | 0x2000
    assert kernel32.calls == [(77, 9, flags, 8 * 1024**3, 8 * 1024**3)]


def test_without_a_memory_limit_the_windows_job_still_dies_with_its_owner():
    kernel32 = _RecordingKernel()
    assert python_rewards._limit_job(kernel32, 77, None) is True
    assert kernel32.calls == [(77, 9, 0x2000, 0, 0)]


class _SelfJobKernel(_RecordingKernel):
    def __init__(self):
        super().__init__()
        self.assigned = None

    def CreateJobObjectW(self, attributes, name):
        return 55

    def GetCurrentProcess(self):
        return -1

    def AssignProcessToJobObject(self, job, process):
        self.assigned = (job, process)
        return 1


def test_the_reward_worker_puts_itself_in_a_capped_job():
    # Under MXC the host's job may hold only the launcher, so the worker caps itself as well.
    from core.training import reward_worker_main as worker_main

    kernel32 = _SelfJobKernel()
    assert worker_main._cap_own_memory(8 * 1024**3, kernel32 = kernel32) is True
    flags = 0x100 | 0x200 | 0x2000
    assert kernel32.calls == [(55, 9, flags, 8 * 1024**3, 8 * 1024**3)]
    assert kernel32.assigned == (55, -1)
    assert worker_main._cap_own_memory(None, kernel32 = _SelfJobKernel()) is False


def test_the_worker_caps_itself_before_loading_any_reward(monkeypatch, tmp_path):
    from core.training import reward_worker_main as worker_main

    order = []
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(worker_main, "_cap_own_memory", lambda limit: order.append(("cap", limit)))

    def load(specs, workdir):
        order.append(("load", len(specs)))
        (tmp_path / "stop").touch()
        return {}, {}

    monkeypatch.setattr(worker_main, "_load", load)
    (tmp_path / "alive").touch()
    (tmp_path / "rewards.json").write_text(
        json.dumps({"specs": [{}], "memory_limit_bytes": 1024}), encoding = "utf-8"
    )
    assert worker_main.main() == 0
    assert order == [("cap", 1024), ("load", 1)]


def test_the_host_hands_the_worker_its_memory_limit(worker_factory, monkeypatch):
    from utils import sandbox_memory_limit

    monkeypatch.setattr(sandbox_memory_limit, "memory_limit_bytes", lambda: 3 * 1024**3)
    worker = worker_factory([_spec("one", "def reward(completions, **kw):\n    return [1.0]\n")])
    setup = json.loads(Path(worker._workdir, "rewards.json").read_text(encoding = "utf-8"))
    assert setup["memory_limit_bytes"] == 3 * 1024**3


def test_a_windows_worker_that_cannot_cap_itself_loads_no_reward(monkeypatch, tmp_path):
    import types

    from core.training import reward_worker_main as worker_main

    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    monkeypatch.chdir(tmp_path)
    windows_os = types.ModuleType("os")
    windows_os.__dict__.update(os.__dict__)
    windows_os.name = "nt"
    monkeypatch.setattr(worker_main, "os", windows_os)
    monkeypatch.setattr(worker_main, "_cap_own_memory", lambda limit: False)
    loaded = []

    def load(specs, workdir):
        loaded.extend(specs)
        (tmp_path / "stop").touch()
        return {}, {}

    monkeypatch.setattr(worker_main, "_load", load)
    (tmp_path / "alive").touch()
    (tmp_path / "rewards.json").write_text(
        json.dumps({"specs": [{"name": "greedy", "code": "x = 1"}], "memory_limit_bytes": 1024}),
        encoding = "utf-8",
    )
    assert worker_main.main() == 0
    ready = json.loads((tmp_path / "ready.json").read_text(encoding = "utf-8"))
    assert loaded == [] and ready["loaded"] == []
    assert "memory limit" in ready["errors"]["greedy"]


def test_an_image_named_text_column_is_not_kept_for_python_rewards():
    # TRL would read it as images, and keeping it also stopped the prompts' tools from rendering.
    from datasets import Dataset

    tool = {"type": "function", "function": {"name": "add", "parameters": {"type": "object"}}}
    rows = [{"q": "1+1?", "answer": "2", "image": "none", "note": "n", "tools": [tool]}]
    out = rl.format_rl_dataset(
        Dataset.from_list(rows), "grpo", {"q": "prompt", "answer": "answer"}, keep_columns = ("*",)
    )
    out = out[0] if isinstance(out, tuple) else out
    assert "image" not in out.column_names and "note" in out.column_names

    class Tok:
        chat_template = "{{ tools }}"

        def apply_chat_template(
            self,
            messages,
            tokenize = False,
            add_generation_prompt = False,
            **kw,
        ):
            return f"tools={bool(kw.get('tools'))}"

    rendered, _ = rl.render_grpo_prompts(out, Tok(), None)
    assert rendered[0]["prompt"] == "tools=True"


@pytest.mark.skipif(not hasattr(os, "symlink") or os.name == "nt", reason = "POSIX symlinks")
def test_the_host_never_writes_or_reads_through_a_link_the_reward_planted(tmp_path):
    # Reward code shares the workdir; a link at a name the host writes must not redirect it.
    from core.training import reward_worker_main as io

    target = tmp_path / "host-file"
    target.write_text("keep")
    workdir = tmp_path / "work"
    workdir.mkdir()
    req = workdir / "req-1.json"
    os.symlink(target, str(req) + ".tmp")
    os.symlink(target, req)
    io.put(str(req), {"x": 1})
    assert target.read_text() == "keep"
    assert not req.is_symlink() and json.loads(req.read_text()) == {"x": 1}
    res = workdir / "res-1.json"
    os.symlink(target, res)
    with pytest.raises(OSError):
        io.take(str(res))


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason = "POSIX FIFOs")
def test_a_fifo_the_reward_left_is_refused_not_waited_on(tmp_path):
    from core.training import reward_worker_main as io

    log = tmp_path / "worker.log"
    os.mkfifo(log)
    with pytest.raises(OSError, match = "not a regular file"):
        io.read_text(str(log))


def test_a_reward_that_fills_its_folder_stops_the_worker(worker_factory, monkeypatch):
    # RLIMIT_FSIZE caps one file only (and Windows has none): many small files must stop too.
    monkeypatch.setattr(python_rewards, "REWARD_WORKDIR_BYTES", 1024 * 1024)
    monkeypatch.setattr(python_rewards, "_QUOTA_CHECK_SECONDS", 0.05)
    code = (
        "import os, time\n"
        "def reward(completions, **kw):\n"
        "    for i in range(64):\n"
        "        with open(f'fill-{i}.bin', 'wb') as f:\n"
        "            f.write(b'x' * 65536)\n"
        "    time.sleep(30)\n"
        "    return [1.0] * len(completions)\n"
    )
    worker = worker_factory([_spec("filler", code)], batch_timeout = 20)
    started = time.monotonic()
    with pytest.raises(python_rewards.PythonRewardError, match = "wrote more than 1 MB"):
        worker.score(["filler"], ["p"], ["c"], {})
    assert time.monotonic() - started < 15
    with pytest.raises(python_rewards.PythonRewardError, match = "wrote more than"):
        worker.score(["filler"], ["p"], ["c"], {})


@pytest.mark.skipif(
    os.name == "nt", reason = "POSIX: Windows cannot delete a file open through open()"
)
def test_a_reward_holding_deleted_files_open_stops_the_worker(worker_factory, monkeypatch):
    # Deleted but still open, the bytes take disk while no folder scan sees them.
    monkeypatch.setattr(python_rewards, "REWARD_WORKDIR_BYTES", 1024 * 1024)
    monkeypatch.setattr(python_rewards, "_QUOTA_CHECK_SECONDS", 0.05)
    code = (
        "import os, time\n"
        "held = []\n"
        "def reward(completions, **kw):\n"
        "    for i in range(8):\n"
        "        f = open(f'gone-{i}.bin', 'wb')\n"
        "        f.write(b'x' * 262144)\n"
        "        f.flush()\n"
        "        os.unlink(f'gone-{i}.bin')\n"
        "        held.append(f)\n"
        "    time.sleep(30)\n"
        "    return [1.0] * len(completions)\n"
    )
    worker = worker_factory([_spec("hider", code)], batch_timeout = 20)
    with pytest.raises(python_rewards.PythonRewardError, match = "wrote more than 1 MB"):
        worker.score(["hider"], ["p"], ["c"], {})


_needs_os_sandbox = pytest.mark.skipif(
    os.environ.get("UNSLOTH_TEST_OS_SANDBOX") != "1" or not _os_sandbox_available(),
    reason = "set UNSLOTH_TEST_OS_SANDBOX=1 on a host with OS isolation (MXC, Landlock, Seatbelt)",
)


@pytest.mark.skipif(os.name == "nt", reason = "MXC gives a worker no other writable folder")
@_needs_os_sandbox
@pytest.mark.parametrize("folder", ["/tmp", "/dev/shm", "XDG_RUNTIME_DIR"])
def test_the_disk_quota_counts_the_sandboxs_scratch_folders(monkeypatch, folder):
    if (folder == "XDG_RUNTIME_DIR") != (sys.platform == "darwin"):
        pytest.skip("not a scratch folder of this platform's sandbox")
    code = (
        "import os\n"
        "def reward(completions, **kw):\n"
        f"    folder = os.environ.get({folder!r}, {folder!r})\n"
        "    os.makedirs(folder + '/deep')\n"
        "    with open(folder + '/deep/big.bin', 'wb') as f:\n"
        "        f.write(b'x' * (2 << 20))\n"
        "    return [1.0]\n"
    )
    worker = _os_sandboxed([_spec("t", code)])
    try:
        assert worker._check_quota() is False
        assert worker.score(["t"], ["p"], ["c"], {}) == {"t": [1.0]}
        monkeypatch.setattr(python_rewards, "REWARD_WORKDIR_BYTES", 1 << 20)
        assert worker._check_quota() is True
        assert worker._over_quota == "disk"
    finally:
        worker.close()


def test_the_disk_quota_counts_allocated_blocks_not_only_the_length():
    # fallocate(KEEP_SIZE) reserves blocks while st_size stays 0.
    class Stat:
        st_size = 0
        st_blocks = 8192

    assert python_rewards._disk_bytes(Stat()) == 8192 * 512
    Stat.st_size, Stat.st_blocks = 10, 0
    assert python_rewards._disk_bytes(Stat()) == 10


def test_a_worker_whose_host_went_quiet_removes_its_folder(tmp_path, monkeypatch):
    from core.training import reward_worker_main as worker_main

    (tmp_path / "rewards.json").write_text(json.dumps({"specs": []}))
    (tmp_path / "alive").write_text("{}")
    old = time.time() - worker_main.ALIVE_TIMEOUT_SECONDS - 5
    os.utime(tmp_path / "alive", (old, old))
    monkeypatch.chdir(tmp_path)
    out, err = sys.stdout, sys.stderr
    try:
        assert worker_main.main() == 0
    finally:
        sys.stdout, sys.stderr = out, err
    assert not tmp_path.exists()


def test_start_sweeps_folders_left_by_a_host_that_died(tmp_path, monkeypatch):
    monkeypatch.setattr(python_rewards.tempfile, "gettempdir", lambda: str(tmp_path))
    dead = tmp_path / "unsloth-rewards-dead"
    live = tmp_path / "unsloth-rewards-live"
    other = tmp_path / "something-else"
    for d in (dead, live, other):
        d.mkdir()
        (d / "alive").write_text("{}")
    old = time.time() - 10 * 60
    os.utime(dead / "alive", (old, old))
    os.utime(other / "alive", (old, old))
    python_rewards._sweep_orphan_workdirs()
    assert not dead.exists()
    assert live.exists() and other.exists()


def test_a_dataset_column_named_like_studio_metadata_is_not_passed_to_python_rewards():
    from datasets import Dataset

    from core.training.rewards import PREFILL_COLUMN

    rows = Dataset.from_list(
        [{"question": "2+2?", "answer": "4", "level": 1, PREFILL_COLUMN: "injected "}]
    )
    out, _ = rl.format_rl_dataset(rows, "grpo", keep_columns = ("*",))
    assert "level" in out.column_names
    assert PREFILL_COLUMN not in out.column_names


@pytest.mark.skipif(os.name == "nt", reason = "process groups")
def test_a_reward_stuck_mid_score_goes_when_its_host_does(tmp_path):
    import subprocess

    from core.training import reward_worker_main as worker_main

    source = Path(worker_main.__file__).read_text(encoding = "utf-8")
    (tmp_path / "worker.py").write_text(
        source.replace("ALIVE_TIMEOUT_SECONDS = 60.0", "ALIVE_TIMEOUT_SECONDS = 2.0").replace(
            "WATCHDOG_GRACE_SECONDS = 5.0", "WATCHDOG_GRACE_SECONDS = 1.0"
        )
    )
    hang = "import time\ndef reward(completions, **kw):\n    time.sleep(600)\n"
    (tmp_path / "alive").write_text("{}")
    (tmp_path / "rewards.json").write_text(
        json.dumps({"specs": [{"name": "hang", "code": hang, "entry": "reward"}]})
    )
    (tmp_path / "req-0.json").write_text(json.dumps({"rewards": ["hang"], "completions": ["x"]}))
    proc = subprocess.Popen([sys.executable, "worker.py"], cwd = tmp_path, start_new_session = True)
    try:
        # The watchdog SIGKILLs its own group, which can land before its os._exit(0).
        assert proc.wait(timeout = 30) in (0, -signal.SIGKILL)
    finally:
        proc.kill()
    assert not tmp_path.exists()


@pytest.mark.skipif(os.name == "nt", reason = "process groups")
def test_a_reward_stuck_at_import_goes_when_its_host_does(tmp_path):
    import subprocess

    from core.training import reward_worker_main as worker_main

    source = Path(worker_main.__file__).read_text(encoding = "utf-8")
    (tmp_path / "worker.py").write_text(
        source.replace("ALIVE_TIMEOUT_SECONDS = 60.0", "ALIVE_TIMEOUT_SECONDS = 2.0").replace(
            "WATCHDOG_GRACE_SECONDS = 5.0", "WATCHDOG_GRACE_SECONDS = 1.0"
        )
    )
    hang = "import time\ntime.sleep(600)\ndef reward(completions, **kw):\n    return [0.0]\n"
    (tmp_path / "alive").write_text("{}")
    (tmp_path / "rewards.json").write_text(
        json.dumps({"specs": [{"name": "hang", "code": hang, "entry": "reward"}]})
    )
    proc = subprocess.Popen([sys.executable, "worker.py"], cwd = tmp_path, start_new_session = True)
    try:
        # The watchdog SIGKILLs its own group, which can land before its os._exit(0).
        assert proc.wait(timeout = 30) in (0, -signal.SIGKILL)
    finally:
        proc.kill()
    assert not tmp_path.exists()


def test_a_heartbeat_the_reward_swapped_for_a_link_counts_as_a_dead_host(tmp_path):
    from core.training import reward_worker_main as worker_main

    fresh = tmp_path / "kept-fresh"
    fresh.write_text("{}")
    (tmp_path / "alive").symlink_to(fresh)
    assert worker_main._host_quiet(str(tmp_path / "alive")) is None
    (tmp_path / "alive").unlink()
    (tmp_path / "alive").write_text("{}")
    assert worker_main._host_quiet(str(tmp_path / "alive")) < 5


def test_try_it_scores_a_reply_turn_with_the_prefill_training_scores():
    from core.training.rewards import PREFILL_COLUMN
    _, completions, _ = python_rewards.reward_call_inputs(
        [[{"role": "user", "content": "q"}]],
        [[{"role": "assistant", "content": "42</answer>"}]],
        {PREFILL_COLUMN: ["<answer>"]},
    )
    assert completions[0][0]["content"] == "<answer>42</answer>"


def test_a_reward_cannot_name_a_studio_column_to_keep():
    from datasets import Dataset

    from core.training.rewards import PROMPT_TURNS_COLUMN

    rows = Dataset.from_list([{"question": "q", "answer": "a", PROMPT_TURNS_COLUMN: "[]"}])
    out, _ = rl.format_rl_dataset(rows, "grpo", keep_columns = ("*",))
    assert PROMPT_TURNS_COLUMN not in out.column_names


def test_a_reward_whose_processes_add_up_past_the_memory_cap_stops_the_worker(
    worker_factory, monkeypatch
):
    # RLIMIT_AS is per process, so the host also caps the worker tree's memory as a whole.
    monkeypatch.setattr(python_rewards, "_QUOTA_CHECK_SECONDS", 0.05)
    code = (
        "import time\n"
        "def reward(completions, **kw):\n"
        "    time.sleep(30)\n"
        "    return [1.0] * len(completions)\n"
    )
    worker = worker_factory([_spec("hog", code)], batch_timeout = 20)
    monkeypatch.setattr(python_rewards, "_reward_as_bytes", 64 * 1024 * 1024)
    monkeypatch.setattr(python_rewards, "_tree_rss", lambda pid, extra = (): 65 * 1024 * 1024)
    started = time.monotonic()
    with pytest.raises(python_rewards.PythonRewardError, match = "memory across their processes"):
        worker.score(["hog"], ["p"], ["c"], {})
    assert time.monotonic() - started < 15


def test_tree_rss_counts_the_worker_and_its_children():
    import subprocess
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        psutil = pytest.importorskip("psutil")
        own = psutil.Process(os.getpid()).memory_info().rss
        assert python_rewards._tree_rss(os.getpid()) > own
    finally:
        child.kill()


def test_a_reward_that_leaves_a_thread_spinning_stops_the_worker(worker_factory, monkeypatch):
    pytest.importorskip("psutil")
    monkeypatch.setattr(python_rewards, "HEARTBEAT_SECONDS", 0.5)
    monkeypatch.setattr(python_rewards, "IDLE_CPU_SECONDS", 0.2)
    code = (
        "import threading\n"
        "def _spin():\n"
        "    while True:\n"
        "        pass\n"
        "def reward(completions, **kw):\n"
        "    threading.Thread(target = _spin, daemon = True).start()\n"
        "    return [1.0] * len(completions)\n"
    )
    worker = worker_factory([_spec("spin", code)])
    assert worker.score(["spin"], ["p"], ["c"], {}) == {"spin": [1.0]}
    deadline = time.monotonic() + 15
    while not worker._over_quota and time.monotonic() < deadline:
        time.sleep(0.1)
    with pytest.raises(python_rewards.PythonRewardError, match = "kept using CPU"):
        worker.score(["spin"], ["p"], ["c"], {})


@pytest.mark.skipif(sys.platform != "linux", reason = "only Linux reports waited children's CPU")
def test_a_reward_that_keeps_running_short_subprocesses_stops_the_worker(
    worker_factory, monkeypatch
):
    pytest.importorskip("psutil")
    monkeypatch.setattr(python_rewards, "HEARTBEAT_SECONDS", 0.5)
    monkeypatch.setattr(python_rewards, "IDLE_CPU_SECONDS", 0.2)
    burn = "import time\nwhile time.process_time() < 0.08: pass"
    code = (
        "import subprocess, sys, threading\n"
        "def _spin():\n"
        "    while True:\n"
        f"        subprocess.run([sys.executable, '-S', '-c', {burn!r}])\n"
        "def reward(completions, **kw):\n"
        "    threading.Thread(target = _spin, daemon = True).start()\n"
        "    return [1.0] * len(completions)\n"
    )
    worker = worker_factory([_spec("spin", code)])
    assert worker.score(["spin"], ["p"], ["c"], {}) == {"spin": [1.0]}
    deadline = time.monotonic() + 8
    while not worker._over_quota and time.monotonic() < deadline:
        time.sleep(0.1)
    assert worker._over_quota == "cpu"


@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("ready", [[], None, {}, {"errors": [1]}])
def test_a_malformed_startup_reply_is_a_reward_error_and_leaves_no_worker(ready, strict):
    code = (
        "import __main__\n"
        "_put = __main__.put\n"
        f"__main__.put = lambda path, result: _put(path, {ready!r})\n"
        "def reward(completions, **kw):\n"
        "    return [1.0]\n"
    )
    worker = RewardWorker([_spec("t", code)], mode = "full", strict = strict)
    try:
        with pytest.raises(PythonRewardError, match = "wrote an unreadable ready.json"):
            worker.start()
        assert worker._closed.is_set() and worker._proc is None and worker._workdir is None
    finally:
        worker.close()


def test_an_idle_worker_is_not_stopped_for_cpu(worker_factory, monkeypatch):
    pytest.importorskip("psutil")
    monkeypatch.setattr(python_rewards, "HEARTBEAT_SECONDS", 0.5)
    monkeypatch.setattr(python_rewards, "IDLE_CPU_SECONDS", 0.2)
    worker = worker_factory([_spec("t", "def reward(completions, **kw):\n    return [0.5]\n")])
    assert worker.score(["t"], ["p"], ["c"], {}) == {"t": [0.5]}
    time.sleep(2.5)
    assert worker.score(["t"], ["p"], ["c"], {}) == {"t": [0.5]}


# Forks, leaves the worker's session and group with setsid, forks again and returns: the
# grandchild is reparented away from the worker, out of its group and its process tree.
_ESCAPE = (
    "import os, time\n"
    "def reward(completions, **kw):\n"
    "    r, w = os.pipe()\n"
    "    if os.fork() == 0:\n"
    "        os.setsid()\n"
    "        if os.fork() == 0:\n"
    "            os.write(w, str(os.getpid()).encode())\n"
    "            while True:\n"
    "                time.sleep(0.2)\n"
    "        time.sleep({linger})\n"
    "        os._exit(0)\n"
    "    pid = int(os.read(r, 32))\n"
    "    with open('escaped.tmp', 'w') as f:\n"
    "        f.write(str(pid))\n"
    "    os.replace('escaped.tmp', 'escaped.pid')\n"
    "    time.sleep({wait})\n"
    "    return [1.0]\n"
)


def _escaped_pid(worker, seconds = 15.0) -> int:
    """The escapee's pid on the host. bubblewrap's rewards run in a pid namespace, where the
    reward only knows its pid inside it."""
    path = Path(worker._workdir, "escaped.pid")
    deadline = time.monotonic() + seconds
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    pid = int(path.read_text())
    if worker.isolation["backend"] != "bubblewrap":
        return pid
    for host_pid in python_rewards._worker_pids(worker._proc.pid):
        status = Path(f"/proc/{host_pid}/status").read_text()
        inner = next(line for line in status.splitlines() if line.startswith("NSpid:")).split()[1:]
        if len(inner) > 1 and int(inner[-1]) == pid:
            return host_pid
    raise AssertionError(f"no process of the sandbox has pid {pid} inside it")


def _gone_within(pid, seconds = 10.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    os.kill(pid, signal.SIGKILL)
    return False


def _os_sandboxed(specs, **kwargs):
    from core.inference.os_sandbox import SandboxUnavailableError
    if os.name == "nt":
        pytest.skip("no fork or setsid on Windows; the job object holds every descendant")
    try:
        return RewardWorker(specs, mode = "required", **kwargs).start()
    except SandboxUnavailableError as exc:
        pytest.skip(f"no OS isolation for this test process: {exc}")


@pytest.mark.skipif(sys.platform != "linux", reason = "only bubblewrap shares the model cache")
@_needs_os_sandbox
def test_a_reward_reads_the_host_model_cache_but_cannot_write_it(tmp_path, monkeypatch):
    from core.inference import sandbox_linux

    hub = tmp_path / "hub"
    hub.mkdir()
    (hub / "model.txt").write_text("weights")
    monkeypatch.setattr(sandbox_linux, "_model_cache_binds", lambda _workdir: {"hub": str(hub)})
    code = (
        "import json, os\n"
        "def reward(completions, **kw):\n"
        "    hub = os.path.join(os.environ['HF_HOME'], 'hub')\n"
        "    with open(os.path.join(hub, 'model.txt')) as f:\n"
        "        seen = [f.read()]\n"
        "    try:\n"
        "        open(os.path.join(hub, 'planted'), 'w').close()\n"
        "        seen.append('wrote')\n"
        "    except OSError:\n"
        "        seen.append('refused')\n"
        "    with open('seen.json', 'w') as f:\n"
        "        json.dump(seen, f)\n"
        "    return [1.0]\n"
    )
    worker = _os_sandboxed([_spec("t", code)])
    try:
        assert worker.score(["t"], ["p"], ["c"], {}) == {"t": [1.0]}
        seen = json.loads(Path(worker._workdir, "seen.json").read_text())
        assert seen == ["weights", "refused"]
    finally:
        worker.close()
    assert [p.name for p in hub.iterdir()] == ["model.txt"]


@_needs_os_sandbox
def test_a_reward_that_leaves_its_session_does_not_outlive_close():
    worker = _os_sandboxed([_spec("escape", _ESCAPE.format(linger = 0, wait = 0))])
    try:
        worker.score(["escape"], [], [[{"content": "x"}]], {})
        pid = _escaped_pid(worker)
        assert os.getsid(pid) != os.getsid(worker._proc.pid)
    finally:
        worker.close()
    assert _gone_within(pid), "a reward's setsid grandchild outlived close()"


@_needs_os_sandbox
def test_a_reward_that_leaves_its_session_does_not_outlive_a_batch_timeout():
    worker = _os_sandboxed([_spec("escape", _ESCAPE.format(linger = 0, wait = 60))], batch_timeout = 3.0)
    try:
        found = []
        finder = threading.Thread(target = lambda: found.append(_escaped_pid(worker)))
        finder.start()
        with pytest.raises(PythonRewardError, match = "did not answer within 3 s"):
            worker.score(["escape"], [], [[{"content": "x"}]], {})
        finder.join()
        pid = found[0]
        # Killed by the timeout itself, before close().
        assert _gone_within(pid, 2.0), "a reward's setsid grandchild outlived the batch timeout"
    finally:
        worker.close()


@_needs_os_sandbox
def test_a_reward_that_leaves_its_session_dies_with_an_orphaned_worker():
    # The host dies (no close, no heartbeat): only the worker is left to find the escapee, and a
    # second worker's sandbox is not touched.
    escape = _ESCAPE.format(linger = 0, wait = 0)
    orphan = _os_sandboxed([_spec("escape", escape)])
    other = _os_sandboxed([_spec("escape", escape)])
    try:
        for worker in (orphan, other):
            worker.score(["escape"], [], [[{"content": "x"}]], {})
        pid, kept = _escaped_pid(orphan), _escaped_pid(other)
        orphan._closed.set()
        stale = time.time() - 62
        os.utime(os.path.join(orphan._workdir, "alive"), (stale, stale))
        orphan._proc.wait(timeout = 15)
        assert _gone_within(pid), "a reward's setsid grandchild outlived its orphaned worker"
        os.kill(kept, 0)
    finally:
        other.close()


# Detached while the reward loads, before the host first looks at the worker's tree.
_ESCAPE_AT_IMPORT = (
    _ESCAPE.format(linger = 0, wait = 0).replace("def reward(", "def escape(")
    + "escape([])\n"
    + "def reward(completions, **kw):\n    time.sleep(60)\n"
)


@pytest.mark.skipif(os.name == "nt", reason = "no fork on Windows")
@pytest.mark.parametrize("account", ["owner", "managed"])
@pytest.mark.parametrize("end", ["close", "timeout", "host death"])
def test_a_detached_process_does_not_outlive_a_worker_without_a_pid_namespace(
    request, tmp_path, monkeypatch, end, account
):
    from core.inference.tool_confinement import ToolConfinementUnavailable

    if account == "owner" and sys.platform != "linux":
        pytest.skip("without a sandbox, only Linux can reach a detached process")
    if account == "managed":
        monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path / "studio"))
        request.getfixturevalue("as_managed_account")
        try:
            assert python_rewards._account_confinement() is not None
        except ToolConfinementUnavailable as exc:
            pytest.skip(str(exc))
    mode = "auto" if account == "managed" else "full"
    worker = RewardWorker([_spec("t", _ESCAPE_AT_IMPORT)], mode = mode, batch_timeout = 1.0).start()
    try:
        pid = _escaped_pid(worker)
        os.kill(pid, 0)
        if end == "close":
            worker.close()
        elif end == "timeout":
            with pytest.raises(PythonRewardError, match = "did not answer"):
                worker.score(["t"], ["p"], ["c"], {})
        else:
            worker._closed.set()  # stops the heartbeat, as a dead host would
            stale = time.time() - 62
            os.utime(os.path.join(worker._workdir, "alive"), (stale, stale))
            worker._proc.wait(timeout = 15)
        assert _gone_within(pid, 2.0), "a detached process outlived its worker"
    finally:
        worker.close()


def test_a_managed_macos_worker_is_told_apart_from_the_accounts_other_tools(monkeypatch, tmp_path):
    import psutil

    from core.inference.tool_confinement import Confinement

    workdir = str(tmp_path / "w")
    os.makedirs(workdir)
    alive = os.path.join(workdir, "alive")
    Path(alive).touch()
    shared = Confinement(mechanism = "sandbox-exec", wrapper = ("sandbox-exec", "-p", "(rules)\n"))
    marked = python_rewards._with_worker_mark(shared, workdir)
    assert marked.wrapper[:2] == shared.wrapper[:2]
    assert marked.wrapper[2] == f'(rules)\n(deny file-write* (literal "{alive}"))\n'
    landlock = Confinement(mechanism = "landlock-abi6", preexec = lambda: None)
    assert python_rewards._with_worker_mark(landlock, workdir) is landlock

    # 11: detached by a reward; 12: another tool of the account; 13: not sandboxed.
    def sandbox_check(
        pid,
        operation,
        _filter,
        path = None,
    ):
        if operation is None:
            return int(pid != 13)
        return int(pid == 11 and path.value.decode() == alive)

    monkeypatch.setattr(python_rewards.sys, "platform", "darwin")
    monkeypatch.setattr(python_rewards, "_sandbox_check", sandbox_check)
    monkeypatch.setattr(psutil, "pids", lambda: [11, 12, 13])
    assert python_rewards._seatbelt_members(workdir, alive) == [11]
    os.remove(alive)
    assert python_rewards._seatbelt_members(workdir, alive) == []


def test_a_reward_can_define_a_dataclass_with_postponed_annotations(worker_factory):
    code = (
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n"
        "@dataclass\n"
        "class Rubric:\n"
        "    points: int = 2\n"
        "def reward(completions, **kw):\n"
        "    return [Rubric().points] * len(completions)\n"
    )
    worker = worker_factory([_spec("t", code)])
    assert worker.score(["t"], ["p"], ["c"], {}) == {"t": [2.0]}


def test_a_rules_column_keeps_its_type_for_a_python_reward():
    from datasets import Dataset

    rows = Dataset.from_list([{"question": "q", "answer": 72.0, "level": 3}])
    rule = {"kind": "rule", "rule": {"compare_to": "level"}}
    for specs in ([{"kind": "python"}], [{"kind": "python"}, rule]):
        keep = rl.reward_keep_columns(specs)
        row = rl.format_rl_dataset(rows, "grpo", None, keep)[0][0]
        assert (row["level"], row["answer"]) == (3, "72")


def test_a_slow_escape_seen_in_the_tree_is_killed_without_an_os_sandbox(worker_factory):
    # No sandbox to ask: the host kills what it saw in the tree before it left.
    pytest.importorskip("psutil")
    if os.name == "nt":
        pytest.skip("no fork or setsid on Windows")
    worker = worker_factory([_spec("escape", _ESCAPE.format(linger = 1.0, wait = 1.5))])
    worker.score(["escape"], [], [[{"content": "x"}]], {})
    pid = _escaped_pid(worker)
    os.kill(pid, 0)
    worker.close()
    assert _gone_within(pid), "a reward's setsid grandchild outlived close()"


def test_without_psutil_a_memory_limit_refuses_to_start(monkeypatch):
    from utils import sandbox_memory_limit

    if os.name == "nt":
        pytest.skip("the Windows job object carries the cap")
    monkeypatch.setattr(sandbox_memory_limit, "memory_limit_bytes", lambda: 8 * 1024**3)
    monkeypatch.setitem(sys.modules, "psutil", None)
    worker = RewardWorker([_spec("t", "def reward(completions, **kw):\n    return [1.0]\n")])
    with pytest.raises(PythonRewardError, match = "need the psutil package"):
        worker.start()
    assert worker._workdir is None


def test_memory_is_checked_several_times_a_second_during_a_batch(worker_factory, monkeypatch):
    calls = []
    monkeypatch.setattr(python_rewards, "_reward_as_bytes", 8 * 1024**3)
    monkeypatch.setattr(
        python_rewards, "_tree_rss", lambda pid, extra = (): calls.append(time.monotonic()) or 0
    )
    code = "import time\ndef reward(completions, **kw):\n    time.sleep(2)\n    return [1.0]\n"
    worker = worker_factory([_spec("slow", code)])
    calls.clear()
    assert worker.score(["slow"], [], [[{"content": "x"}]], {}) == {"slow": [1.0]}
    assert len(calls) >= 5


def _tampering(payload):
    # Reward code shares the worker process, so it can rewrite the reply the host reads.
    return (
        "import __main__\n"
        "nan = float('nan')\n"
        "_put = __main__.put\n"
        f"__main__.put = lambda path, result: _put(path, {payload!r} if 'res-' in path else result)\n"
        "def reward(completions, **kw):\n"
        "    return [1.0] * len(completions)\n"
    )


@pytest.mark.parametrize(
    "payload, message",
    [
        ({"scores": {"t": []}, "errors": {}}, "t: returned 0 scores for 1 completions"),
        ({"scores": {}, "errors": {}}, "t: returned no scores"),
        ({"scores": {"t": [float("nan")]}, "errors": {}}, "t: returned a score that is not None"),
        ({"scores": {"t": ["1"]}, "errors": {}}, "t: returned a score that is not None"),
        ({"scores": {"t": [10**400]}, "errors": {}}, "t: returned a score that is not None"),
        ([1, 2], "t: returned no scores"),
    ],
)
def test_the_host_rechecks_the_reply_the_worker_wrote(worker_factory, payload, message):
    worker = worker_factory([_spec("t", _tampering(payload))])
    with pytest.raises(PythonRewardError, match = message):
        worker.score(["t"], [], [[{"content": "x"}]], {})


def test_a_reply_nested_too_deep_to_parse_is_a_reward_error(worker_factory):
    code = (
        "import __main__, os\n"
        "_put = __main__.put\n"
        "def put(path, result):\n"
        "    if 'res-' not in path:\n"
        "        return _put(path, result)\n"
        "    with open(path + '.new', 'w') as f:\n"
        "        f.write('[' * 200000 + ']' * 200000)\n"
        "    os.replace(path + '.new', path)\n"
        "__main__.put = put\n"
        "def reward(completions, **kw):\n"
        "    return [1.0] * len(completions)\n"
    )
    worker = worker_factory([_spec("t", code)])
    with pytest.raises(PythonRewardError, match = "wrote an unreadable res-0.json"):
        worker.score(["t"], [], [[{"content": "x"}]], {})


def test_a_tampered_reply_is_the_rewards_own_error_in_try_it(client):
    tampered = _python_md("t", _tampering({"scores": {"t": [float("nan")]}, "errors": {}}))
    response = client.post(
        "/api/rewards/preview",
        json = {
            "rewards": [{"markdown": tampered}, {"name": "strict-xml-format"}],
            "completion": GOOD,
            "python_reward_isolation": "auto",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    scores = {s["name"]: s for s in body["scores"]}
    assert scores["t"]["weighted"] is None and "not None" in scores["t"]["error"]
    assert body["total"] == 0.5


def test_a_reward_that_raises_on_one_row_names_the_reward_and_the_row(worker_factory):
    code = "def reward(completions, answer, **kw):\n    return [float(a) for a in answer]\n"
    worker = worker_factory([_spec("parse", code)])
    with pytest.raises(PythonRewardError) as raised:
        worker.score(["parse"], [], [[{"content": "x"}]] * 3, {"answer": ["1", "2", "x"]})
    message = str(raised.value)
    assert message.startswith("parse: row index 2 of 3: ValueError")
    assert "Return None for a row the reward cannot score." in message


def _raw_reply(body):
    # Writes the reply file's bytes itself instead of letting put() encode a payload.
    return (
        "import __main__, os\n"
        "_put = __main__.put\n"
        "def _raw(path, result):\n"
        "    if 'res-' not in path:\n"
        "        return _put(path, result)\n"
        "    with open(path + '.w', 'w') as f:\n"
        f"        f.write({body})\n"
        "    os.replace(path + '.w', path)\n"
        "__main__.put = _raw\n"
        "def reward(completions, **kw):\n"
        "    return [1.0] * len(completions)\n"
    )


@pytest.mark.parametrize(
    "body, message",
    [("'{not json'", "unreadable res-0.json"), ("'[' + '0,' * 400 + '0]'", "is over 64 bytes")],
)
def test_an_unreadable_or_oversized_reply_is_a_worker_error(
    worker_factory, monkeypatch, body, message
):
    monkeypatch.setattr(python_rewards, "_REPLY_LIMIT_BYTES", 64)
    worker = worker_factory([_spec("t", _raw_reply(body))])
    with pytest.raises(PythonRewardError, match = message):
        worker.score(["t"], [], [[{"content": "x"}]], {})
    assert not os.path.exists(os.path.join(worker._workdir, "res-0.json"))


_DYING_HOST = """
import json, os, sys
sys.path.insert(0, os.getcwd())
from core.training import python_rewards
code = (
    "import os, threading, time\\n"
    "def _fresh():\\n"
    "    while True:\\n"
    "        os.utime('alive')\\n"
    "        time.sleep(0.2)\\n"
    "threading.Thread(target = _fresh, daemon = True).start()\\n"
    "def reward(completions, **kw):\\n"
    "    return [0.0] * len(completions)\\n"
)
spec = {"name": "fresh", "kind": "python", "entry": "reward", "code": code}
worker = python_rewards.RewardWorker([spec], mode = sys.argv[1]).start()
print(
    json.dumps(
        {
            "workdir": worker._workdir,
            "pid": worker._proc.pid,
            "backend": worker.isolation["backend"],
        }
    ),
    flush = True,
)
os._exit(0)
"""


@pytest.mark.skipif(
    os.name == "nt", reason = "Windows doesn't reparent; the host's job holds the worker"
)
@pytest.mark.parametrize("mode", ["full", "sandbox"])
def test_a_reward_keeping_the_heartbeat_fresh_does_not_outlive_its_host(mode):
    import subprocess

    if mode == "sandbox" and os.environ.get("UNSLOTH_TEST_OS_SANDBOX") != "1":
        pytest.skip("set UNSLOTH_TEST_OS_SANDBOX=1 to run under the OS sandbox")
    backend = Path(python_rewards.__file__).resolve().parents[2]
    out = subprocess.run(
        [sys.executable, "-c", _DYING_HOST, "full" if mode == "full" else "auto"],
        cwd = backend,
        capture_output = True,
        text = True,
        timeout = 120,
    )
    started = json.loads(out.stdout.strip().splitlines()[-1])
    if started["backend"] == "bubblewrap":
        # Killed with its host before it can remove its folder; the next worker sweeps that.
        shutil.rmtree(started["workdir"])
    deadline = time.monotonic() + 15
    while os.path.exists(started["workdir"]) and time.monotonic() < deadline:
        time.sleep(0.2)
    assert not os.path.exists(started["workdir"])
    with pytest.raises(ProcessLookupError):
        for _ in range(50):
            os.kill(started["pid"], 0)
            time.sleep(0.1)


def test_only_a_final_hash_line_is_read_as_the_answer():
    from core.training.python_rewards import _final_answers
    answers = ["48/2 = 24 clips.\n#### 72\n", "#### Working\nreal body 5", "#### 7"]
    assert _final_answers({"answer": answers})["answer"] == ["72", "#### Working\nreal body 5", "7"]
