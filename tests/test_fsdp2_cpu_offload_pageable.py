# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2 cpu_offload with pageable CPU shards (FSDP2Config.cpu_offload_pin_memory = False, env
UNSLOTH_FSDP2_CPU_OFFLOAD_PIN_MEMORY=0), for hosts that cap pinned memory: shards stay unpinned and training
matches the pinned run bit for bit."""

import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_units import REPO, _load_native  # noqa: E402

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
    # A CPU mesh never pins.
    assert native._offload_pin_memory(cfg(None), cpu) is False
    assert native._offload_pin_memory(cfg(True), cpu) is False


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

    def run(pin, half = False):
        # half: float32 params under float16 autocast, so offloaded decoder Linears use the half-gather shadow.
        model = _build("hf-internal-testing/tiny-random-LlamaForCausalLM", "AutoModelForCausalLM").cuda().train()
        cfg = native.FSDP2Config(param_dtype = None if half else torch.float32, fit_layout = False,
                                 cpu_offload = True, device = "cuda")
        cfg.cpu_offload_pin_memory = pin
        native.shard_model(model, cfg)
        locals_ = [p._local_tensor if isinstance(p, DTensor) else p for p in model.parameters()]
        on_cpu = sum(t.device.type == "cpu" for t in locals_)
        pinned = sum(t.device.type == "cpu" and t.is_pinned() for t in locals_)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = 1e-3)
        losses = []
        for step in range(3):
            ids = torch.randint(3, 1000, (2, 16), generator = torch.Generator().manual_seed(step)).cuda()
            with torch.autocast("cuda", dtype = torch.float16, enabled = half):
                loss = model(input_ids = ids, labels = ids, use_cache = False).loss
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none = True)
            losses.append(loss.item())
        shadows = [fp._unsloth_half_shadow for m in model.modules()
                   for fp in m.__dict__.get("_unsloth_half_params", ())
                   if getattr(fp, "_unsloth_half_shadow", None) is not None]
        weights = [(p.full_tensor() if isinstance(p, DTensor) else p).detach().float().cpu()
                   for p in model.parameters()]
        return dict(on_cpu = on_cpu, pinned = pinned, losses = losses, shadows = len(shadows),
                    pinned_shadows = sum(t.is_pinned() for t in shadows)), weights

    res = {{}}
    for half in (False, True):
        a, wa = run(None, half)
        b, wb = run(False, half)
        res["half" if half else "fp32"] = dict(pinned_run = a, pageable_run = b,
                                              same_weights = all(torch.equal(x, y) for x, y in zip(wa, wb)))
    print("RESULT " + json.dumps(res))
    dist.destroy_process_group()
    """
)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason = "CPUOffloadPolicy pins only for a CUDA mesh"
)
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
    for name in ("fp32", "half"):
        pinned, pageable = res[name]["pinned_run"], res[name]["pageable_run"]
        assert pinned["on_cpu"] > 0 and pinned["pinned"] == pinned["on_cpu"], name
        assert pageable["on_cpu"] == pinned["on_cpu"] and pageable["pinned"] == 0, name
        assert pageable["losses"] == pinned["losses"], name
        assert res[name]["same_weights"], name
    half = res["half"]
    assert half["pinned_run"]["shadows"] > 0
    assert half["pinned_run"]["pinned_shadows"] == half["pinned_run"]["shadows"]
    assert half["pageable_run"]["shadows"] == half["pinned_run"]["shadows"]
    assert half["pageable_run"]["pinned_shadows"] == 0
