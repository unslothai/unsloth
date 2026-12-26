# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
if not (torch.distributed.is_available() and torch.distributed.is_gloo_available()):
    pytest.skip("torch without gloo", allow_module_level = True)

MODULE = Path(__file__).resolve().parents[1] / "unsloth" / "_gloo_worker_threads.py"

PREAMBLE = """
import datetime, faulthandler, importlib.util, os, sys
faulthandler.dump_traceback_later(150, exit = True)
import torch, torch.distributed as dist
spec = importlib.util.spec_from_file_location("_gloo_worker_threads", sys.argv[1])
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)
store = dist.FileStore(sys.argv[2], 1)  # Windows torch has no HashStore
"""

GROUPS = """
needed = guard.limit_gloo_worker_threads()
assert needed == (guard._affected(torch.__version__) and "UNSLOTH_GLOO_ONE_WORKER_THREAD" not in os.environ)
assert guard.limit_gloo_worker_threads() == needed
dist.init_process_group(
    "gloo", store = store, rank = 0, world_size = 1, timeout = datetime.timedelta(seconds = 77)
)
def options(group):
    return group._get_backend(torch.device("cpu")).options
world = options(dist.group.WORLD)
default = options(dist.new_group([0]))
own = dist.ProcessGroupGloo._Options()
own._devices = [dist.ProcessGroupGloo.create_device(hostname = "127.0.0.1")]
own._timeout = datetime.timedelta(seconds = 55)
explicit = dist.ProcessGroupGloo(dist.PrefixStore("explicit", store), 0, 1, own).options
assert world._timeout == datetime.timedelta(seconds = 77), world._timeout
assert explicit._timeout == datetime.timedelta(seconds = 55), explicit._timeout
assert len(world._devices) == 1
threads = [o._threads for o in (world, default, explicit)]
assert threads == ([1, 1, 1] if needed else [2, 2, 2]), threads
x = torch.arange(3.0)
dist.all_reduce(x)
assert x.tolist() == [0, 1, 2]
print("OK", flush = True)
dist.destroy_process_group()
"""

NESTED_WAIT = """
guard.limit_gloo_worker_threads()
dist.init_process_group("gloo", store = store, rank = 0, world_size = 1)
def again(future):
    return dist.all_reduce(future.value()[0], async_op = True).get_future().wait()[0]
out = dist.all_reduce(torch.ones(4), async_op = True).get_future().then(again).wait()
assert out.tolist() == [1, 1, 1, 1]
print("OK", flush = True)
dist.destroy_process_group()
"""

STRESS = """
import time
guard.limit_gloo_worker_threads()
torch.set_num_threads(1)
dist.init_process_group("gloo", store = store, rank = 0, world_size = 1)
ops, name, x = torch.ops._c10d_functional, dist.group.WORLD.group_name, torch.ones(4)
end = time.monotonic() + 5
while time.monotonic() < end:
    for out in [ops.all_gather_into_tensor(x, 1, name) for _ in range(64)]:
        ops.wait_tensor(out)
print("OK", flush = True)
dist.destroy_process_group()
"""


LOOPBACK = {"linux": "lo", "darwin": "lo0"}.get(sys.platform)


def _run(body, tmp_path, **env):
    if (
        sys.platform == "darwin"
    ):  # the default device resolves the hostname, which can be slow on CI Macs
        env.setdefault("GLOO_SOCKET_IFNAME", LOOPBACK)
    proc = subprocess.run(
        [sys.executable, "-c", PREAMBLE + body, str(MODULE), str(tmp_path / "store")],
        env = dict(os.environ, CUDA_VISIBLE_DEVICES = "", OMP_NUM_THREADS = "1", **env),
        capture_output = True,
        text = True,
        timeout = 180,
    )
    assert proc.returncode == 0 and "OK" in proc.stdout, (proc.returncode, proc.stderr[-3000:])


def _module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("_gloo_worker_threads_under_test", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "version, affected",
    [
        ("2.6.0", False),
        ("2.7.1+cu126", False),
        ("2.8.0", True),
        ("2.10.0+cpu", True),
        ("2.15.0", True),
        ("2.16.0+cu130", False),
        ("2.17.0.dev20261221+cpu", False),
        ("unknown", False),
    ],
)
def test_affected_versions(version, affected):
    assert _module()._affected(version) is affected


def test_every_group_gets_one_worker_thread(tmp_path):
    _run(GROUPS, tmp_path)


@pytest.mark.skipif(LOOPBACK is None, reason = "no known loopback interface name on this platform")
def test_the_socket_interface_variable_is_kept(tmp_path):
    _run(GROUPS, tmp_path, GLOO_SOCKET_IFNAME = LOOPBACK)


def test_long_named_collectives_do_not_corrupt_the_heap(tmp_path):
    _run(STRESS, tmp_path)


@pytest.mark.parametrize("body", [GROUPS, NESTED_WAIT], ids = ["groups", "nested_wait"])
def test_the_opt_out_keeps_two_threads(tmp_path, body):
    _run(body, tmp_path, UNSLOTH_GLOO_ONE_WORKER_THREAD = "0")


EXIT = """
import atexit
at_exit = []
atexit.register = lambda call, *args: at_exit.append((call, *args))
guard.limit_gloo_worker_threads()
assert not at_exit  # a run without gloo waits for nothing
dist.init_process_group("gloo", store = store, rank = 0, world_size = 1)
dist.new_group([0])
waits = [args for args in at_exit if args[0] is guard.time.sleep]
assert waits == ([] if "UNSLOTH_GLOO_EXIT_WAIT" in os.environ else [(guard.time.sleep, guard._EXIT_WAIT)]), at_exit
print("OK", flush = True)
"""


@pytest.mark.parametrize(
    "env",
    [{}, {"UNSLOTH_GLOO_ONE_WORKER_THREAD": "0"}, {"UNSLOTH_GLOO_EXIT_WAIT": "0"}],
    ids = ["default", "two_threads", "off"],
)
def test_a_process_with_gloo_groups_waits_once_at_exit(tmp_path, env):
    """Else gloo's thread can still be freeing the last all-reduce when Python shuts down, and the process aborts."""
    _run(EXIT, tmp_path, **env)


@pytest.mark.parametrize("error", [ModuleNotFoundError, OSError])
def test_a_missing_or_broken_torch_is_left_to_the_later_checks(monkeypatch, error):
    import builtins

    module, real_import = _module(), builtins.__import__

    def no_torch(name, *args, **kwargs):
        if name == "torch":
            raise error("torch")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_torch)
    assert module.limit_gloo_worker_threads() is False


@pytest.mark.parametrize("attributes", [{}, {"__version__": "2.10.0"}], ids = ["bare", "no_C"])
def test_a_leftover_torch_folder_is_left_to_the_later_checks(monkeypatch, attributes):
    import types

    hollow = types.ModuleType("torch")
    hollow.__dict__.update(attributes)
    monkeypatch.setitem(sys.modules, "torch", hollow)
    assert _module().limit_gloo_worker_threads() is False
