# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Partial FSDP2 CPU offload (FSDP2Config.cpu_offload_units / UNSLOTH_FSDP2_CPU_OFFLOAD_UNITS): only the
last N decoder units get CPUOffloadPolicy, the earlier units and the root keep theirs on the device.
gloo CPU world of 2: which units offload, and two training steps that match full offload and no offload."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_layout_agree_gloo import REPO_ID, _init, _spawn  # noqa: E402
from test_fsdp2_native_units import _build, _load_native  # noqa: E402


def _offloaded(module):
    state = module._get_fsdp_state()
    groups = getattr(state, "_fsdp_param_groups", None)
    if groups is None:
        groups = [state._fsdp_param_group]
    return any(getattr(fp, "offload_to_cpu", False) for g in groups if g for fp in g.fsdp_params)


def _run(native, offload, units):
    from torch.distributed.tensor import DTensor

    rank = int(os.environ["RANK"])
    model = _build(REPO_ID, "AutoModelForCausalLM").train()
    cfg = native.FSDP2Config(param_dtype = torch.float32, fit_layout = False, cpu_offload = offload)
    cfg.cpu_offload_units = units
    native.shard_model(model, cfg)
    blocks = list(model._unsloth_fsdp2_units)
    flags = {"blocks": [_offloaded(b) for b in blocks], "root": _offloaded(model)}
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr = 0.1)
    losses = []
    for step in range(2):
        ids = torch.randint(
            3, 1000, (2, 16), generator = torch.Generator().manual_seed(10 * rank + step)
        )
        loss = model(input_ids = ids, labels = ids, use_cache = False).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
        losses.append(loss.item())
    weights = {
        n: (p.full_tensor() if isinstance(p, DTensor) else p).detach().clone()
        for n, p in model.named_parameters()
    }
    return {"flags": flags, "losses": losses, "weights": weights}


def _worker(rank, world, port, out, path):
    dist = _init(rank, world, port)
    try:
        native = _load_native()
        res = {
            "none": _run(native, False, None),
            "all": _run(native, True, None),
            "last1": _run(native, True, 1),
            "zero": _run(native, True, 0),
        }
        if rank == 0:
            torch.save(res, path)
            out.put("ok")
    except Exception as exc:
        import traceback
        out.put({"error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"[-3000:]})
    finally:
        dist.destroy_process_group()


def test_partial_cpu_offload_units(tmp_path):
    pytest.importorskip("transformers")
    path = str(tmp_path / "partial_offload.pt")
    payloads = _spawn(_worker, path)
    assert payloads == ["ok"], payloads
    res = torch.load(path)
    for name, r in res.items():
        print("PARTIAL_OFFLOAD", name, r["flags"], r["losses"])
    assert res["none"]["flags"] == {"blocks": [False, False], "root": False}
    assert res["all"]["flags"] == {"blocks": [True, True], "root": True}
    assert res["last1"]["flags"] == {"blocks": [False, True], "root": False}
    assert res["zero"]["flags"] == {"blocks": [False, False], "root": False}
    for name in ("all", "last1", "zero"):
        assert res[name]["losses"] == res["none"]["losses"], name
        for n, w in res["none"]["weights"].items():
            torch.testing.assert_close(res[name]["weights"][n], w, rtol = 0, atol = 0, msg = n)


def test_partial_cpu_offload_env(monkeypatch):
    native = _load_native()
    monkeypatch.setenv("UNSLOTH_FSDP2_CPU_OFFLOAD_UNITS", "3")
    monkeypatch.delenv("UNSLOTH_FSDP2_CPU_OFFLOAD", raising = False)
    cfg = native.FSDP2Config.from_env()
    assert cfg.cpu_offload is True and cfg.cpu_offload_units == 3
    monkeypatch.setenv("UNSLOTH_FSDP2_CPU_OFFLOAD_UNITS", "all")
    cfg = native.FSDP2Config.from_env()
    assert cfg.cpu_offload is False and cfg.cpu_offload_units is None
    monkeypatch.setenv("UNSLOTH_FSDP2_CPU_OFFLOAD_UNITS", "x")
    with pytest.raises(ValueError):
        native.FSDP2Config.from_env()
