# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Runs in a process TRL spawns, which must not import Unsloth or touch CUDA (stdlib only at import)."""

import asyncio
import functools
import importlib
import inspect
import os
import sys
import time

SWITCH = "UNSLOTH_ASYNC_GRPO_CONCURRENT_ENV_REWARDS"
LIMIT = "UNSLOTH_ASYNC_GRPO_ENV_REWARD_CONCURRENCY"
METRIC = "unsloth/env_rewards_concurrent"
_MARK = "_unsloth_concurrent_env_rewards"
# What the wrapper relies on in TRL's AsyncRolloutLoop._generate_loop (TRL 1.18 to 1.20).
_NAMES = frozenset(
    (
        "_env_reward_types",
        "get_reward",
        "_environment_pool",
        "environment_factories",
        "generate_one",
        "_tool_pool",
    )
)


def enabled(environ = None):
    value = (os.environ if environ is None else environ).get(SWITCH, "1")
    return value.strip().lower() not in ("0", "false", "no", "off")


def supports(loop_cls):
    method = getattr(loop_cls, "_generate_loop", None)
    if getattr(method, _MARK, False):
        return True
    code = getattr(method, "__code__", None)
    return code is not None and inspect.iscoroutinefunction(method) and _NAMES <= set(code.co_names)


def _limit(loop):
    try:
        value = int(os.environ.get(LIMIT, "0"))
    except ValueError:
        value = 0
    if value > 0:
        return value
    # Not _kv_cap: TRL's KV probe starts it lower and raises it later, after this bound is read.
    default = getattr(getattr(loop, "config", None), "max_concurrent_rollouts", None)
    return max(1, int(default or getattr(loop, "_kv_cap", 1) or 1))


def wrap_generate_loop(original):
    @functools.wraps(original)
    async def _generate_loop(self, stop_event):
        reward_types = tuple(getattr(self, "_env_reward_types", None) or ())
        if (
            not reward_types
            or getattr(self, "environment_factories", None) is None
            or not enabled()
        ):
            return await original(self, stop_event)
        event_loop = asyncio.get_running_loop()
        semaphore = asyncio.Semaphore(_limit(self))
        drawn = {"env": None}

        # TRL calls generate_one right after drawing its environment: the last one drawn belongs to that call.
        def tracking(pool):
            base = type(pool)

            def pop(pool_self, *args):
                env = base.pop(pool_self, *args)
                drawn["env"] = env
                return env

            return type("UnslothTrackedPool", (base,), {"pop": pop})(pool)

        def tracked(factory):
            @functools.wraps(factory)
            def make(*args, **kwargs):
                env = factory(*args, **kwargs)
                drawn["env"] = env
                return env

            return make

        pools, factories = self._environment_pool, self.environment_factories
        self._environment_pool = {name: tracking(pool) for name, pool in pools.items()}
        self.environment_factories = {name: tracked(factory) for name, factory in factories.items()}
        generate_one = self.generate_one

        _missing = object()

        def restore(env, previous):
            if previous is _missing:
                env.__dict__.pop("get_reward", None)
            else:
                env.get_reward = previous

        async def graded(rollout_coro, env, get_reward, previous):
            rollout = await rollout_coro
            t0 = time.monotonic()
            if inspect.iscoroutinefunction(get_reward):
                async with semaphore:
                    value = await get_reward()
            else:
                value = await event_loop.run_in_executor(self._tool_pool, get_reward)
            self._rates["env/reward_s"][0] += time.monotonic() - t0

            async def read_reward():
                # TRL's loop calls this once, after the task finished, in place of grading.
                restore(env, previous)
                counters = getattr(self, "_counters", None)
                if counters is not None:
                    counters[METRIC] = counters.get(METRIC, 0) + 1
                return value

            # Shadowed only now, after generation: tools calling self.get_reward() see the real one.
            env.get_reward = read_reward
            return rollout

        def generate_one_graded(prompt, tools, *args, **kwargs):
            env, drawn["env"] = drawn["env"], None
            rollout_coro = generate_one(prompt, tools, *args, **kwargs)
            if env is None or type(env) not in reward_types:
                return rollout_coro
            get_reward = env.get_reward
            previous = getattr(env, "__dict__", {}).get("get_reward", _missing)
            # Check that shadowing works before grading, or TRL would grade a __slots__ / frozen environment twice.
            try:
                env.get_reward = get_reward
                restore(env, previous)
            except (AttributeError, TypeError):
                return rollout_coro
            return graded(rollout_coro, env, get_reward, previous)

        self.generate_one = generate_one_graded
        try:
            return await original(self, stop_event)
        finally:
            try:
                del self.generate_one
            except AttributeError:
                pass
            for name, pool in self._environment_pool.items():
                pools[name][:] = list(pool)
            self._environment_pool, self.environment_factories = pools, factories

    setattr(_generate_loop, _MARK, True)
    return _generate_loop


def patch_loop_class(loop_cls):
    """Wrap loop_cls._generate_loop in place; True when it is (or already was) wrapped."""
    if loop_cls is None or not supports(loop_cls):
        return False
    method = loop_cls.__dict__.get("_generate_loop")
    if method is None:
        return False
    if not getattr(method, _MARK, False):
        loop_cls._generate_loop = wrap_generate_loop(method)
    return True


def skip_consumed_loop(loop_cls, skip, **kwargs):
    """Lives here so the pickled partial never imports Unsloth; skip holds absolute prompt indices."""

    class SkipConsumedLoop(loop_cls):
        def filter_prompt(self, row_index, row, epoch):
            if epoch * len(self.dataset) + row_index in self._unsloth_resume_skip:
                return False
            return super().filter_prompt(row_index, row, epoch)

    SkipConsumedLoop.__name__ = SkipConsumedLoop.__qualname__ = loop_cls.__name__
    loop = SkipConsumedLoop(**kwargs)
    n = len(loop.dataset)
    skip = set(skip)
    # TRL raises when filter_prompt rejects a whole epoch, so one prompt of such an epoch is generated.
    per_epoch = {}
    for index in skip:
        per_epoch.setdefault(index // n, []).append(index)
    for indices in per_epoch.values():
        if len(indices) >= n:
            skip.discard(max(indices))
    loop._unsloth_resume_skip = frozenset(skip)
    return loop


def child_entry(module_name, target, *args):
    if enabled():
        try:
            module = importlib.import_module(module_name)
            if patch_loop_class(getattr(module, "AsyncRolloutLoop", None)):
                print(
                    "Unsloth: AsyncGRPO rollout process grades environment rewards concurrently.",
                    flush = True,
                )
        except Exception as e:
            print(f"Unsloth: Could not patch the AsyncGRPO rollout loop: {e}", flush = True)
    return target(*args)


def report_engagement(module_name, queue):
    """Diagnostic child target: whether TRL's loop is patched in this process, and what it imported."""
    loop_cls = getattr(importlib.import_module(module_name), "AsyncRolloutLoop", None)
    queue.put(
        dict(
            patched = bool(getattr(getattr(loop_cls, "_generate_loop", None), _MARK, False)),
            unsloth_imported = "unsloth" in sys.modules,
            module = __name__,
        )
    )


class SpawnContext:
    """Wraps the worker's multiprocessing context: TRL's rollout process starts in child_entry."""

    def __init__(self, ctx, child_main, module_name):
        self._ctx = ctx
        self._child_main = child_main
        self._module_name = module_name

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    def Process(
        self,
        group = None,
        target = None,
        name = None,
        args = (),
        kwargs = None,
        *,
        daemon = None,
    ):
        # Only by the top-level name: the package path would make the child import Unsloth.
        if (
            target is not None
            and target is self._child_main
            and enabled()
            and child_entry.__module__ == __name__ == "_unsloth_async_grpo_rollout"
        ):
            target, args = child_entry, (self._module_name, target, *args)
        return self._ctx.Process(
            group = group, target = target, name = name, args = args, kwargs = kwargs or {}, daemon = daemon
        )


def install(worker, async_module):
    """Point an AsyncRolloutWorker's spawn at child_entry; True when installed."""
    child_main = getattr(async_module, "_child_main", None)
    ctx = getattr(worker, "_mp_ctx", None)
    if not enabled() or child_main is None or ctx is None or isinstance(ctx, SpawnContext):
        return False
    if not supports(getattr(async_module, "AsyncRolloutLoop", None)):
        return False
    worker._mp_ctx = SpawnContext(ctx, child_main, async_module.__name__)
    return True
