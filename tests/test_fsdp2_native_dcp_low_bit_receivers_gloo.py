# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Sharded FSDP2 optimizer_dcp checkpoints resumed into a different low-bit optimizer.

1. An AdamW4bit directory with packed row shards, read by a local-shard bitsandbytes AdamW8bit or by torchao
   AdamW4bit / AdamW8bit, must restore the same moments as the dense export of the same state (bitsandbytes
   used to keep the step and zero both moments; torchao raised KeyError 'exp_avg' on the next step).
2. A torchao AdamW4bit directory read by torchao AdamW8bit, and the reverse, must load (dcp.load used to
   fail copying one torchao subclass into the other) and hold the saved moments requantized.
3. A mixed AdamW4bit directory (a replicated weight's 8-bit codes beside packed shards) read by bitsandbytes:
   the 8-bit codes must be decoded, not cast to floats and requantized as moments."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1]

_PROBE = r"""
import json, os, sys, types
from pathlib import Path

out, root, section = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
for name in ("unsloth", "unsloth.models", "unsloth.optimizers"):
    mod = sys.modules[name] = types.ModuleType(name)
    mod.__path__ = [str(root / name.replace(".", "/"))]
import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
import bitsandbytes as bnb
from torchao.optim import AdamW4bit as AO4, AdamW8bit as AO8
from unsloth.models import fsdp2_native as f
from unsloth.models.fsdp2_bnb_optim import localize_bnb_optimizer
from unsloth.optimizers import adamw_4bit as a

assert Path(f.__file__).resolve().is_relative_to(root)
assert not torch.cuda.is_available()
dist.init_process_group("gloo")
rank = dist.get_rank()


def local(x):
    return x.to_local() if isinstance(x, DTensor) else x


def dense(x):
    x = local(x)
    return x.dequantize() if hasattr(x, "dequantize") and type(x) is not torch.Tensor else x


def model():
    torch.manual_seed(4)
    net = torch.nn.Sequential(torch.nn.Linear(128, 256, bias = False), torch.nn.Linear(256, 128, bias = True))
    fully_shard(net)
    return net


def train(net, opt, steps = 2):
    torch.manual_seed(5 + rank)
    for _ in range(steps):
        net(torch.randn(8, 128)).square().mean().backward()
        opt.step()
        opt.zero_grad()


def receiver(kind, net):
    params = list(net.parameters())
    if kind == "bnb":
        opt = bnb.optim.AdamW8bit(params, lr = 1e-3, eps = 1e-6)
        assert localize_bnb_optimizer(opt)
        return opt
    if kind == "ao4_256":
        return AO4(params, lr = 1e-3, eps = 1e-6, block_size = 256)
    return {"ao4": AO4, "ao8": AO8}[kind](params, lr = 1e-3, eps = 1e-6)


def moments(opt, net):
    rows = []
    for p in net.parameters():
        st = opt.state[p]
        if "absmax1" in st:
            pair = []
            for k, i in (("state1", "1"), ("state2", "2")):
                codes, absmax = local(st[k]).reshape(-1), st["absmax" + i]
                block = next(b for b in (64, 128, 256, 512, 1024, 2048, 4096) if -(-codes.numel() // b) == absmax.numel())
                pair.append(bnb.functional.dequantize_blockwise(codes, absmax = absmax, code = st["qmap" + i],
                    blocksize = block).float())
            rows.append(pair)
        else:
            keys = ("state1", "state2") if "state1" in st else ("exp_avg", "exp_avg_sq")
            rows.append([dense(st[k]).float().reshape(-1) for k in keys])
    return rows


def compare(rows, refs):
    worst, exact = 0.0, True
    for got, want in zip(rows, refs):
        for g, w in zip(got, want):
            exact = exact and torch.equal(g, w)
            worst = max(worst, float((g - w).norm() / w.norm().clamp_min(1e-30)))
    return worst, exact


result = {}


def packed_receivers():
    # 1. Unsloth AdamW4bit (packed row shards) -> bitsandbytes / torchao.
    net = model()
    src = a.AdamW4bitFromTrainer(list(net.parameters()), lr = 1e-3, eps = 1e-6)
    train(net, src)
    packed, dense_dir = out / "packed", out / "dense"
    f.native_save_optimizer_sharded(net, src, packed)
    os.environ["UNSLOTH_ADAMW_4BIT_DCP_PACKED"] = "0"
    f.native_save_optimizer_sharded(net, src, dense_dir)
    del os.environ["UNSLOTH_ADAMW_4BIT_DCP_PACKED"]
    w = next(net.parameters())
    saved = src.state[w]
    # The writer packed this weight's row shards (m_codes / v_codes), not dense exp_avg / exp_avg_sq.
    result["packed_source"] = any(k.endswith(".m_codes") for k in f._read_dcp_metadata(packed))
    m, v = a._dequantize_4bit(saved, local(w).numel(), a._table(), 1e-6) if "m_codes" in saved else (None, None)
    for kind in ("bnb", "ao4", "ao8"):
        row = {}
        try:
            ref_net = model()
            ref = receiver(kind, ref_net)
            f.native_load_optimizer_sharded(ref_net, ref, dense_dir)
            refs = moments(ref, ref_net)
            new = model()
            opt = receiver(kind, new)
            f.native_load_optimizer_sharded(new, opt, packed)
            rows = moments(opt, new)
            row["vs_dense_export"], row["exact"] = compare(rows, refs)
            row["vs_source"] = compare(rows[:1], [[m, v]])[0]
            row["nonzero"] = all(bool(t.any()) for r in rows for t in r)
            row["steps"] = [int(opt.state[p]["step"]) for p in new.parameters()]
            train(new, opt, 1)
            row["stepped"] = True
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        result[kind] = row


def torchao_switch():
    # 2. Switch bit widths or just the block size (Trainer uses 256, torchao uses 128).
    for a_kind, b_kind in (("ao4", "ao8"), ("ao8", "ao4"), ("ao4_256", "ao4")):
        row = {}
        net = model()
        src = receiver(a_kind, net)
        train(net, src)
        path = out / a_kind
        f.native_save_optimizer_sharded(net, src, path)
        want = moments(src, net)
        try:
            new = model()
            opt = receiver(b_kind, new)
            f.native_load_optimizer_sharded(new, opt, path)
            got = moments(opt, new)
            row["vs_source"] = compare(got, want)[0]
            row["types"] = sorted({type(local(opt.state[p]["exp_avg"])).__name__ for p in new.parameters()})
            # Same as requantizing the saved values in the receiver's own format.
            req = []
            for p, wm in zip(new.parameters(), want):
                pair = []
                for key, signed, val in (("exp_avg", True, wm[0]), ("exp_avg_sq", False, wm[1])):
                    buf = local(opt._new_buffer(p, signed))
                    buf.copy_(val.reshape(buf.shape))
                    pair.append(dense(buf).float().reshape(-1))
                req.append(pair)
            row["vs_requant"], row["exact"] = compare(got, req)
            train(new, opt, 1)
            row["stepped"] = True
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        result[a_kind + "->" + b_kind] = row

    # Same class and block size keep the saved codes exactly.
    net = model()
    src = receiver("ao4", net)
    train(net, src)
    f.native_save_optimizer_sharded(net, src, out / "same")
    new = model()
    opt = receiver("ao4", new)
    f.native_load_optimizer_sharded(new, opt, out / "same")
    result["same"] = compare(moments(opt, new), moments(src, net))


def mixed():
    # 3. AdamW4bit with a replicated 8-bit weight (FSDP2 ignored_params) beside a packed sharded one.
    def net_for(plain):
        torch.manual_seed(4)
        net = torch.nn.Sequential(torch.nn.Linear(128, 128, bias = False), torch.nn.Linear(128, 256, bias = False))
        fully_shard(net, ignored_params = {net[0].weight} if plain else set())
        return net

    net = net_for(True)
    p, q = net.parameters()
    src = a.AdamW4bitFromTrainer([dict(params = [p]), dict(params = [q])], token_row_ids = {id(p)},
        embedding_bits = 8, lr = 1e-3, eps = 1e-6)
    train(net, src)
    st = src.state[p]
    want = [a._dequantize_8bit(st["state" + i], st["absmax" + i], st["qmap" + i]).float().reshape(-1) for i in "12"]
    # The ignored weight is not synchronized here, so each rank's state differs; DCP keeps one rank's copy of each key.
    wants = [[torch.empty_like(w) for w in want] for _ in range(2)]
    for i in range(2):
        dist.all_gather([wants[r][i] for r in range(2)], want[i])
    f.native_save_optimizer_sharded(net, src, out / "mixed")
    for plain in (True, False):
        row = {}
        try:
            new = net_for(plain)
            opt = receiver("bnb", new)
            f.native_load_optimizer_sharded(new, opt, out / "mixed")
            got = moments(opt, new)[0]
            refs = [w if plain else [x.reshape(128, 128).chunk(2)[rank].reshape(-1) for x in w] for w in wants]
            # DCP may keep each moment from a different rank.
            row["vs_source"] = max(min(compare([[g]], [[ref[i]]])[0] for ref in refs) for i, g in enumerate(got))
            train(new, opt, 1)
            row["stepped"] = True
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        result["bnb_" + ("replicated" if plain else "sharded")] = row


{"packed": packed_receivers, "switch": torchao_switch, "mixed": mixed}[section]()
(out / f"result{rank}.json").write_text(json.dumps(result))
dist.destroy_process_group()
"""


def _version(name):
    try:
        module = __import__(name)
    except Exception:
        return None
    return tuple(int(x) for x in module.__version__.split("+")[0].split(".")[:2])


_SKIPS = (
    pytest.mark.skipif(
        tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) < (2, 7),
        reason = "torch < 2.7: CPU FSDP2 all-gather fails",
    ),
    pytest.mark.skipif(_version("torchao") is None, reason = "needs torchao"),
    pytest.mark.skipif(_version("bitsandbytes") is None, reason = "needs bitsandbytes"),
)


def _run(tmp_path, section):
    probe = tmp_path / "probe.py"
    probe.write_text(_PROBE)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES = "",
        HIP_VISIBLE_DEVICES = "",
        UNSLOTH_CPU_ADAMW4BIT_NATIVE = "0",
        UNSLOTH_CPU_SR_NATIVE = "0",
        OMP_NUM_THREADS = "1",
        GLOO_SOCKET_IFNAME = "lo",
        # torchao's 4-bit and 8-bit steps compile one function; a shared inductor cache can hand the 8-bit
        # optimizer the 4-bit kernel. Keep this run's cache private.
        TORCHINDUCTOR_CACHE_DIR = str(tmp_path / "inductor"),
        TORCHINDUCTOR_FX_GRAPH_CACHE = "0",
        TORCHINDUCTOR_AUTOGRAD_CACHE = "0",
    )
    env.pop("UNSLOTH_ADAMW_4BIT_DCP_PACKED", None)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2"]
    cmd += [str(probe), str(tmp_path), str(_ROOT), section]
    proc = subprocess.run(cmd, env = env, capture_output = True, text = True, timeout = 900, cwd = tmp_path)
    files = [tmp_path / f"result{rank}.json" for rank in (0, 1)]
    assert proc.returncode == 0 and all(f.is_file() for f in files), (
        proc.stdout[-3000:] + proc.stderr[-6000:]
    )
    results = [json.loads(f.read_text()) for f in files]
    for rank, result in enumerate(results):
        print(rank, json.dumps(result))
    return results


def _skips(fn):
    for mark in _SKIPS:
        fn = mark(fn)
    return fn


@_skips
def test_packed_adamw4bit_dcp_resumes_into_bnb_and_torchao(tmp_path):
    for rank, result in enumerate(_run(tmp_path, "packed")):
        assert result["packed_source"], result
        for kind in ("bnb", "ao4", "ao8"):
            row = result[kind]
            assert "error" not in row and row.get("stepped"), (rank, kind, row)
            # The packed directory restores exactly what the dense export of the same state does.
            assert row["exact"] and row["nonzero"], (rank, kind, row)
            assert row["steps"] == [2, 2, 2], (rank, kind, row)
            # Requantized into the receiver: 8-bit stays close, 4-bit within its own resolution.
            assert row["vs_source"] < (0.25 if kind == "ao4" else 0.05), (rank, kind, row)


@_skips
def test_torchao_dcp_resumes_across_4bit_and_8bit(tmp_path):
    for rank, result in enumerate(_run(tmp_path, "switch")):
        for pair in ("ao4->ao8", "ao8->ao4", "ao4_256->ao4"):
            row = result[pair]
            assert "error" not in row and row.get("stepped"), (rank, pair, row)
            assert row["exact"], (rank, pair, row)
            assert row["vs_source"] < (0.25 if pair.endswith("ao4") else 0.05), (rank, pair, row)
        # Same class and block size: the saved codes are copied as they are.
        assert result["same"][1], (rank, result["same"])


@_skips
def test_mixed_adamw4bit_dcp_resumes_into_bnb(tmp_path):
    for rank, result in enumerate(_run(tmp_path, "mixed")):
        for kind in ("bnb_replicated", "bnb_sharded"):
            row = result[kind]
            assert "error" not in row and row.get("stepped"), (rank, kind, row)
            # Requantized by bitsandbytes: close to the saved 8-bit moments, not code values cast to floats.
            assert row["vs_source"] < 0.05, (rank, kind, row)
