# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""FSDP2Config.cpu_offload_pin_memory = False: CPU shards stay pageable and train bit for bit like pinned ones."""

import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import importlib
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import REPO, _load_native  # noqa: E402
from real_accelerator import has_real_cuda  # noqa: E402  (tests/_shared, on sys.path via tests/conftest.py)

ENV = "UNSLOTH_FSDP2_CPU_OFFLOAD_PIN_MEMORY"


def test_pin_memory_env(monkeypatch):
    native = _load_native()
    monkeypatch.delenv(ENV, raising = False)
    assert native.FSDP2Config.from_env().cpu_offload_pin_memory is None
    for value, expected in (("0", False), ("false", False), ("1", True), ("auto", None)):
        monkeypatch.setenv(ENV, value)
        assert native.FSDP2Config.from_env().cpu_offload_pin_memory is expected, value


def test_pin_memory_policy():
    native = _load_native()
    cuda, cpu = torch.device("cuda", 0), torch.device("cpu")
    cfg = lambda pin: SimpleNamespace(cpu_offload_pin_memory = pin)  # noqa: E731
    assert native._offload_pin_memory(cfg(None), cuda) is True
    assert native._offload_pin_memory(cfg(True), cuda) is True
    assert native._offload_pin_memory(cfg(False), cuda) is False
    assert native._offload_pin_memory(cfg(None), cpu) is False
    assert native._offload_pin_memory(cfg(True), cpu) is False


@pytest.mark.skipif(not has_real_cuda(), reason = "pinning needs a CUDA runtime")
def test_half_gather_shadow_follows_policy_pin():
    # Single-rank FSDP2 skips the all-gather, so the shadow is driven directly.
    _load_native()
    half = importlib.import_module("unsloth.models.fsdp2_half_gather")
    for pin in (True, False):
        data = torch.randn(64)
        fp = SimpleNamespace(
            offload_to_cpu = True,
            pin_memory = pin,
            _sharded_param_data = data,
            device = torch.device("cuda", 0),
        )
        (out,) = half._half_input(fp)
        torch.cuda.synchronize()
        assert fp._unsloth_half_shadow.is_pinned() is pin
        assert torch.equal(out.cpu(), data.to(torch.float16))


_WORKER = textwrap.dedent(
    """
    import os, sys, datetime, json
    import torch, torch.distributed as dist
    sys.path.insert(0, {tests!r})
    from test_fsdp2_native_units import _build, _load_native
    from torch.distributed.tensor import DTensor
    os.environ.update(MASTER_ADDR = "127.0.0.1", MASTER_PORT = {port!r}, RANK = "0", WORLD_SIZE = "1",
                      LOCAL_RANK = "0", UNSLOTH_FSDP2 = "1")
    torch.cuda.set_device(0)
    dist.init_process_group("nccl", rank = 0, world_size = 1, timeout = datetime.timedelta(seconds = 120))
    native = _load_native()

    def run(pin):
        model = _build("hf-internal-testing/tiny-random-LlamaForCausalLM", "AutoModelForCausalLM").cuda().train()
        cfg = native.FSDP2Config(param_dtype = torch.float32, fit_layout = False, cpu_offload = True,
                                 device = "cuda")
        cfg.cpu_offload_pin_memory = pin
        native.shard_model(model, cfg)
        locals_ = [p._local_tensor if isinstance(p, DTensor) else p for p in model.parameters()]
        on_cpu = sum(t.device.type == "cpu" for t in locals_)
        pinned = sum(t.device.type == "cpu" and t.is_pinned() for t in locals_)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-3)
        losses = []
        for step in range(3):
            ids = torch.randint(3, 1000, (2, 16), generator = torch.Generator().manual_seed(step)).cuda()
            loss = model(input_ids = ids, labels = ids, use_cache = False).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none = True)
            losses.append(loss.item())
        weights = [(p.full_tensor() if isinstance(p, DTensor) else p).detach().float().cpu()
                   for p in model.parameters()]
        return dict(on_cpu = on_cpu, pinned = pinned, losses = losses), weights

    a, wa = run(None)
    b, wb = run(False)
    same = all(torch.equal(x, y) for x, y in zip(wa, wb))
    print("RESULT " + json.dumps(dict(pinned_run = a, pageable_run = b, same_weights = same)))
    dist.destroy_process_group()
    """
)


@pytest.mark.skipif(not has_real_cuda(), reason = "CPUOffloadPolicy pins only for a CUDA mesh")
def test_pageable_offload_trains_like_pinned(tmp_path):
    pytest.importorskip("transformers")
    from tests._rendezvous_port import free_port

    script = tmp_path / "worker.py"
    script.write_text(
        _WORKER.format(tests = os.path.dirname(os.path.abspath(__file__)), port = str(free_port()))
    )
    env = dict(os.environ, PYTHONPATH = REPO + os.pathsep + os.environ.get("PYTHONPATH", ""))
    env.pop(ENV, None)
    proc = subprocess.run(
        [sys.executable, str(script)], capture_output = True, text = True, env = env, timeout = 600
    )
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    assert proc.returncode == 0 and lines, proc.stdout[-2000:] + proc.stderr[-4000:]
    import json

    res = json.loads(lines[-1][len("RESULT ") :])
    print(res)
    pinned, pageable = res["pinned_run"], res["pageable_run"]
    assert pinned["on_cpu"] > 0 and pinned["pinned"] == pinned["on_cpu"]
    assert pageable["on_cpu"] == pinned["on_cpu"] and pageable["pinned"] == 0
    assert pageable["losses"] == pinned["losses"]
    assert res["same_weights"]


def test_pinned_policy_requests_exact_pinned_blocks(monkeypatch):
    native = _load_native()
    import types

    calls = []
    fake = types.ModuleType("unsloth_zoo.gradient_checkpointing")
    fake._maybe_enable_exact_pinned = lambda: calls.append("exact") or True
    monkeypatch.setitem(sys.modules, "unsloth_zoo.gradient_checkpointing", fake)
    cuda, cpu = torch.device("cuda", 0), torch.device("cpu")
    cfg = lambda pin: SimpleNamespace(cpu_offload_pin_memory = pin)  # noqa: E731
    for config, device, pinned in (
        (cfg(None), cuda, True),
        (cfg(False), cuda, False),
        (cfg(None), cpu, False),
    ):
        calls.clear()
        assert native._cpu_offload_policy(config, device).pin_memory is pinned
        assert calls == (["exact"] if pinned else [])
    # An older unsloth_zoo without the helper still builds the pinned policy.
    monkeypatch.setitem(sys.modules, "unsloth_zoo.gradient_checkpointing", types.ModuleType("stub"))
    assert native._cpu_offload_policy(cfg(None), cuda).pin_memory is True
