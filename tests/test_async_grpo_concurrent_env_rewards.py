# Unsloth - 2x faster, 60% less VRAM LLM training and finetuning
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""CPU checks: environment rewards are graded concurrently in TRL's real AsyncGRPO rollout loop.

TRL's own `AsyncRolloutLoop._generate_loop` runs here against a fake generator, with environments whose
`get_reward` sleeps an uneven, per-rollout delay. Stock TRL grades them one at a time and admits nothing new
meanwhile; the patched loop grades inside each rollout task. Every reward must land on the rollout that produced
it, every environment must go back to the pool once per rollout, and none may be leased twice. The spawn tests
start real child processes the way TRL's worker does, from three kinds of main module.
"""

import asyncio
import collections
import os
import subprocess
import sys
import textwrap
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

import pytest

async_module = pytest.importorskip("trl.trainer.async_grpo_trainer")

ROLLOUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    os.pardir,
    "unsloth",
    "models",
    "_async_grpo_rollout",
)
ROLLOUT_DIR = os.path.abspath(ROLLOUT_DIR)
if ROLLOUT_DIR not in sys.path:
    sys.path.append(ROLLOUT_DIR)
import _unsloth_async_grpo_rollout as rollout  # noqa: E402

if not hasattr(async_module, "AsyncRolloutLoop") or not rollout.supports(
    async_module.AsyncRolloutLoop
):
    pytest.skip(
        "TRL's rollout loop has no environment-owned rewards (TRL < 1.18)", allow_module_level = True
    )

GENERATIONS = 4
GROUPS = 12
KV_CAP = 8
GEN_S = 0.05
DELAYS = [0.20, 0.02, 0.12, 0.05, 0.30, 0.01, 0.08, 0.15]


def _stock_generate_loop():
    method = async_module.AsyncRolloutLoop._generate_loop
    while getattr(method, "_unsloth_concurrent_env_rewards", False):
        method = method.__wrapped__
    return method


def _expected(rid):
    return float(sum(map(ord, rid)))


def _run(
    generate_loop,
    scale = 1.0,
    tool_peeks = False,
    turns = (),
):
    lock = threading.Lock()
    stats = collections.Counter()
    gen_end, dispatch, peeked = [], [], []

    class Env:
        def __init__(self):
            stats["created"] += 1
            self.busy = False
            self.rid = None
            if (
                scale != 1.0
            ):  # an instance-level override of the class's get_reward, kept across reuse
                plain = self.get_reward
                self.get_reward = lambda: scale * plain()

        def reset(self, **row):
            with lock:
                stats["resets"] += 1
                stats["double_lease"] += self.busy
            self.busy = True
            self.rid = row["rid"]
            return f" [{self.rid}]"

        def get_reward(self):
            with lock:
                stats["graders"] += 1
                stats["peak_graders"] = max(stats["peak_graders"], stats["graders"])
            time.sleep(DELAYS[int(self.rid.split("-")[1]) % len(DELAYS)])
            with lock:
                stats["graders"] -= 1
            return _expected(self.rid)

        def peek(self):  # a tool that reads the reward mid-rollout
            return self.get_reward()

    class Pool(list):
        def append(self, env):
            env.busy = False
            stats["released"] += 1
            super().append(env)

    loop = object.__new__(async_module.AsyncRolloutLoop)
    loop.config = types.SimpleNamespace(num_generations = GENERATIONS)
    loop._heartbeat_value = types.SimpleNamespace(value = 0.0)
    loop._kv_cap = KV_CAP
    loop._fits_token_allowance = lambda: True
    loop._multi_environment = False
    loop.environment_factories = {None: Env}
    loop._environment_pool = {None: Pool([Env()])}
    loop._env_reward_types = [Env]
    loop._standalone_tools = []
    loop._model_version_value = types.SimpleNamespace(value = 0)
    loop._rollouts_unqueued = 0
    loop._tokens_per_rollout = 0.0
    loop._concurrency = 0
    loop._total_rollouts = 0
    loop._total_completion_tokens = 0
    loop._counters = collections.defaultdict(float)
    loop._rates = collections.defaultdict(lambda: [0.0, 0])
    loop._tool_pool = ThreadPoolExecutor(max_workers = KV_CAP)
    payloads = []

    def push_metrics(*args, **kwargs):  # as TRL: send the rates accumulated so far, then clear them
        payloads.append({key: tuple(value) for key, value in loop._rates.items()})
        loop._rates.clear()

    loop._push_metrics = push_metrics
    loop._push_rollout_metrics = push_metrics
    loop._put_in_buffer = lambda *a: None
    count = iter(range(10**9))

    def work():
        i = next(count)
        g = i // GENERATIONS
        return g, g, {"prompt": [{"role": "user", "content": f"g{g}"}], "rid": f"r-{i}"}

    loop._repeat_iterator = lambda: iter(work, None)

    async def generate_one(
        prompt,
        tools,
        group_id = 0,
    ):
        rid = prompt[-1]["content"].split("[")[-1].rstrip("]")
        dispatch.append(time.monotonic())
        if tool_peeks:
            (peek,) = [t for t in tools if t.__name__ == "peek"]
            value = await asyncio.get_running_loop().run_in_executor(None, peek)
            peeked.append(value == scale * _expected(rid))
        await asyncio.sleep(GEN_S)
        gen_end.append(time.monotonic())
        return async_module.Rollout(
            completion = [{"role": "assistant", "content": rid}],
            completion_ids = [1],
            turns = list(turns),
        )

    loop.generate_one = generate_one

    async def main():
        loop._groups_to_score = asyncio.Queue(maxsize = 1000)
        stop = asyncio.Event()
        t0 = time.monotonic()
        task = asyncio.create_task(generate_loop(loop, stop))
        groups = [await loop._groups_to_score.get() for _ in range(GROUPS)]
        wall = time.monotonic() - t0
        stop.set()
        await asyncio.wait_for(task, 30)
        return groups, wall

    try:
        groups, wall = asyncio.run(main())
    finally:
        loop._tool_pool.shutdown(wait = True)
    delays = []
    for end in gen_end:
        later = [d for d in dispatch if d >= end]
        if later:
            delays.append(later[0] - end)
    wrong = sum(
        reward is None
        or reward[0] is not Env
        or reward[1] != scale * _expected(completion[0]["content"])
        for group in groups
        for completion, reward in zip(group.completions, group.env_rewards, strict = True)
    )
    return dict(
        wall = wall,
        wrong = wrong,
        rollouts = sum(len(g.completions) for g in groups),
        admission_delay = sum(delays) / len(delays),
        metric = loop._counters.get(rollout.METRIC, 0),
        pool_is_original = type(loop._environment_pool[None]) is Pool,
        peeked = peeked,
        payloads = payloads,
        **stats,
    )


def _check_bookkeeping(result):
    assert result["rollouts"] == GROUPS * GENERATIONS
    assert result["wrong"] == 0
    assert result["double_lease"] == 0
    # Rollouts still in flight at stop are cancelled holding their environment, as in TRL.
    assert result["released"] <= result["resets"] <= result["released"] + KV_CAP
    assert result["released"] >= GROUPS * GENERATIONS
    assert result["pool_is_original"]


def test_stock_trl_grades_serially():
    stock = _run(_stock_generate_loop())
    _check_bookkeeping(stock)
    assert stock["peak_graders"] == 1
    assert stock["metric"] == 0


def test_patched_loop_grades_concurrently(monkeypatch):
    monkeypatch.delenv(rollout.SWITCH, raising = False)
    stock = _run(_stock_generate_loop())
    patched = _run(rollout.wrap_generate_loop(_stock_generate_loop()))
    _check_bookkeeping(patched)
    assert patched["peak_graders"] > 1
    assert patched["metric"] >= GROUPS * GENERATIONS
    assert patched["admission_delay"] < stock["admission_delay"] / 3, (stock, patched)
    assert patched["wall"] < stock["wall"] / 2, (stock, patched)


def test_reward_seconds_pushed_with_their_count(monkeypatch):
    # env/reward_s is a (seconds, count) rate. TRL pushes and clears the rates for each rollout with turns,
    # just before reading its reward, so the seconds must be added where the count is.
    monkeypatch.delenv(rollout.SWITCH, raising = False)
    monkeypatch.setattr(async_module, "_chain_to_sequences", lambda rollout: ([[1]], []))
    for generate_loop in (
        _stock_generate_loop(),
        rollout.wrap_generate_loop(_stock_generate_loop()),
    ):
        payloads = _run(generate_loop, turns = [None])["payloads"]
        rates = [p["env/reward_s"] for p in payloads if "env/reward_s" in p]
        assert rates and all(count > 0 for _, count in rates), rates


def test_instance_override_and_tool_reads(monkeypatch):
    # An environment that overrides get_reward on the instance keeps that override on every reuse, and a tool
    # calling self.get_reward() during generation gets the real reward, not the shadow.
    monkeypatch.delenv(rollout.SWITCH, raising = False)
    patched = _run(rollout.wrap_generate_loop(_stock_generate_loop()), scale = 10.0, tool_peeks = True)
    _check_bookkeeping(patched)
    assert patched["peeked"] and all(patched["peeked"])
    assert patched["peak_graders"] > 1


def test_kill_switch(monkeypatch):
    monkeypatch.setenv(rollout.SWITCH, "0")
    off = _run(rollout.wrap_generate_loop(_stock_generate_loop()))
    _check_bookkeeping(off)
    assert off["peak_graders"] == 1
    assert off["metric"] == 0


def test_async_grader_bound(monkeypatch):
    loop = types.SimpleNamespace(_kv_cap = 8)
    monkeypatch.setenv(rollout.LIMIT, "2")
    assert rollout._limit(loop) == 2
    monkeypatch.delenv(rollout.LIMIT)
    assert rollout._limit(loop) == 8


def test_rl_wires_the_worker():
    # The trainer process's AsyncRolloutWorker subclass installs the spawn entry after TRL's __init__.
    src = open(os.path.join(ROLLOUT_DIR, os.pardir, "rl.py"), encoding = "utf-8").read()
    worker = src[src.index("class AsyncRolloutWorker(async_module.AsyncRolloutWorker):") :]
    worker = worker[: worker.index("async_module.AsyncRolloutWorker = AsyncRolloutWorker")]
    assert worker.index("super().__init__(*args, **kwargs)") < worker.index(
        "load_rollout_module().install(self, async_module)"
    )


_SPAWN = """
import multiprocessing as mp, sys
sys.path.append(sys.argv[1])
import _unsloth_async_grpo_rollout as rollout
NAME = "trl.trainer.async_grpo_trainer"
def run():
    ctx = rollout.SpawnContext(mp.get_context("spawn"), rollout.report_engagement, NAME)
    q = ctx.Queue()
    p = ctx.Process(target = rollout.report_engagement, args = (NAME, q), daemon = True)
    p.start()
    print("CHILD", q.get(timeout = 120)); p.join()
"""


@pytest.mark.parametrize("style", ["guarded_main", "top_level", "notebook"])
def test_rollout_child_is_patched_without_importing_unsloth(style, tmp_path):
    env = {k: v for k, v in os.environ.items() if k != rollout.SWITCH}
    if style == "notebook":
        cmd = [sys.executable, "-c", _SPAWN + "run()\n", ROLLOUT_DIR]
    else:
        body = _SPAWN + (
            "if __name__ == '__main__':\n    run()\n"
            if style == "guarded_main"
            else "import trl.trainer.async_grpo_trainer\nif __name__ == '__main__':\n    run()\n"
        )
        script = tmp_path / "train.py"
        script.write_text(textwrap.dedent(body))
        cmd = [sys.executable, str(script), ROLLOUT_DIR]
    out = subprocess.run(cmd, env = env, capture_output = True, text = True, timeout = 300, cwd = tmp_path)
    assert out.returncode == 0, out.stderr[-3000:]
    line = [l for l in out.stdout.splitlines() if l.startswith("CHILD")][-1]
    assert "'patched': True" in line and "'unsloth_imported': False" in line, line
    assert "'module': '_unsloth_async_grpo_rollout'" in line, line


def test_spawn_context_kill_switch(monkeypatch):
    import multiprocessing as mp

    monkeypatch.setenv(rollout.SWITCH, "0")
    worker = types.SimpleNamespace(_mp_ctx = mp.get_context("spawn"))
    assert rollout.install(worker, async_module) is False
    monkeypatch.delenv(rollout.SWITCH)
    assert rollout.install(worker, async_module) is True
    assert isinstance(worker._mp_ctx, rollout.SpawnContext)
    assert rollout.install(worker, async_module) is False  # once
