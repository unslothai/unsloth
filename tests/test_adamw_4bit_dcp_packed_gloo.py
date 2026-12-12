# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""AdamW4bit under native FSDP2 sharded (DCP) optimizer checkpoints: 4-bit moments are written as their packed
codes and scales (not float32 moments), resume exactly at the same layout, and reshard to another world size."""

import multiprocessing
import os
import sys

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts
    os.environ["HIP_VISIBLE_DEVICES"] = ""

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_adamw_4bit_gloo import _load_adamw_4bit  # noqa: E402
from test_fsdp2_native_dcp_resume_gloo import _free_port, _init  # noqa: E402
from test_fsdp2_native_units import _load_native  # noqa: E402

# Weights (out, in) of 128 / 384 / 65 rows (65 splits 33 / 32 over two ranks), each row whole 128-element blocks;
# the bias keeps 32-bit state.


class _Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.a = torch.nn.Linear(256, 128, bias = False)
        self.b = torch.nn.Linear(128, 384, bias = True)
        self.c = torch.nn.Linear(384, 65, bias = False)

    def forward(self, x):
        return self.c(torch.tanh(self.b(torch.tanh(self.a(x)))))


def _model():
    from torch.distributed.fsdp import fully_shard

    model = _Net()
    for m in (model.a, model.b, model.c):
        fully_shard(m)
    fully_shard(model)
    return model


def _step(model, opt, step, rank):
    g = torch.Generator().manual_seed(1000 * step + rank)
    x = torch.randn(8, 256, generator = g)
    y = torch.randn(8, 65, generator = g)
    loss = ((model(x) - y) ** 2).mean()
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none = True)


def _opt(A, model):
    return A.AdamW4bit(model.parameters(), lr = 1e-2, weight_decay = 0.01, min_4bit_numel = 256)


def _local_state(opt):
    out = {}
    for i, p in enumerate(p for g in opt.param_groups for p in g["params"]):
        st = opt.state.get(p, {})
        out[i] = {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in st.items()}
    return out


def _state_diff(a, b):
    bad = []
    for i in sorted(set(a) | set(b)):
        x, y = a.get(i, {}), b.get(i, {})
        if set(x) != set(y):
            bad.append((i, sorted(x), sorted(y)))
            continue
        for k in x:
            if not torch.equal(torch.as_tensor(x[k]), torch.as_tensor(y[k])):
                bad.append((i, k))
    return bad


def _full(model):
    return {n: p.full_tensor().detach().clone() for n, p in model.named_parameters()}


def _load_weights(model, full):
    from torch.distributed.tensor import distribute_tensor
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(distribute_tensor(full[n], p.device_mesh, p.placements))


def _dir_bytes(path):
    return sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path))


def _save_case(rank, world, tmp):
    native, A = _load_native(), _load_adamw_4bit()
    res = {}
    model = _model()
    opt = _opt(A, model)
    for step in range(1, 6):
        _step(model, opt, step, rank)
    res["kinds"] = sorted("4" if "m_codes" in st else "32" for st in opt.state.values())
    weights = _full(model)
    saved_state = _local_state(opt)
    sub = os.path.join(tmp, os.environ.get("CASE_NAME", "ckpt"))
    native.native_save_optimizer_sharded(model, opt, sub)
    # The save leaves the live state as it was.
    res["live_state_unchanged"] = not _state_diff(saved_state, _local_state(opt))
    if rank == 0:
        torch.save(weights, sub + ".weights.pt")
        res["bytes"] = _dir_bytes(sub)
        from torch.distributed.checkpoint import FileSystemReader

        md = FileSystemReader(sub).read_metadata().state_dict_metadata
        res["keys"] = sorted({k.rsplit(".", 1)[-1] for k in md if k.startswith("state.")})
        res["dense_entries"] = sum(k.endswith(".exp_avg") for k in md)
    for step in range(6, 9):
        _step(model, opt, step, rank)
    ref = _full(model)

    resumed = _model()
    _load_weights(resumed, weights)
    opt2 = _opt(A, resumed)
    native.native_load_optimizer_sharded(resumed, opt2, sub)
    res["state_diff"] = _state_diff(saved_state, _local_state(opt2))
    for step in range(6, 9):
        _step(resumed, opt2, step, rank)
    got = _full(resumed)
    res["weights_exact"] = all(torch.equal(got[n], ref[n]) for n in ref)
    res["weights_max_diff"] = max((got[n] - ref[n]).abs().max().item() for n in ref)
    return res


def _reshard_case(rank, world, tmp):
    """Loads checkpoints saved at another world size: returns the resumed local state per checkpoint."""
    native, A = _load_native(), _load_adamw_4bit()
    out = {}
    for name in ("packed", "dense"):
        sub = os.path.join(tmp, name)
        model = _model()
        _load_weights(model, torch.load(sub + ".weights.pt", weights_only = True))
        opt = _opt(A, model)
        native.native_load_optimizer_sharded(model, opt, sub)
        out[name] = _local_state(opt)
        for step in range(6, 8):
            _step(model, opt, step, rank)
        out[name + ".weights"] = _full(model)
    # Compared here: tensors sent back through the queue would outlive this process.
    return {
        "state_diff": _state_diff(out["packed"], out["dense"]),
        "weights_exact": all(
            torch.equal(out["packed.weights"][n], out["dense.weights"][n])
            for n in out["dense.weights"]
        ),
        "kinds": sorted("4" if "m_codes" in st else "32" for st in out["packed"].values()),
    }


def _worker(rank, world, port, out, tmp, mode, env):
    os.environ.update(env)
    dist = _init(rank, world, port, timeout = 120)
    try:
        r = _save_case(rank, world, tmp) if mode == "save" else _reshard_case(rank, world, tmp)
        out.put((rank, r))
    except BaseException as exc:
        import traceback
        out.put((rank, {"crash": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}))
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def _run(
    tmp,
    world,
    mode,
    env = None,
    timeout = 300,
):
    import queue

    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    port = _free_port()
    procs = [
        ctx.Process(target = _worker, args = (r, world, port, out, tmp, mode, env or {}))
        for r in range(world)
    ]
    for p in procs:
        p.start()
    results = {}
    try:
        for _ in procs:
            rank, r = out.get(timeout = timeout)
            results[rank] = r
    except queue.Empty:
        pass
    finally:
        for p in procs:
            p.join(timeout = 60)
            if p.is_alive():
                p.kill()
    assert sorted(results) == list(range(world)), f"ranks did not report: {results}"
    for rank, r in results.items():
        assert "crash" not in r, r["crash"]
    return results


_CPU_FSDP2 = pytest.mark.skipif(
    tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) < (2, 7),
    reason = "torch < 2.7: CPU FSDP2 all-gather fails",
)


@_CPU_FSDP2
def test_adamw_4bit_dcp_saves_packed_and_resumes_exactly(tmp_path):
    (tmp_path / "nocol").mkdir()
    packed = _run(str(tmp_path), 2, "save", {"CASE_NAME": "packed"})
    dense = _run(
        str(tmp_path), 2, "save", {"CASE_NAME": "dense", "UNSLOTH_ADAMW_4BIT_DCP_PACKED": "0"}
    )
    print("PACKED", {r: {k: v for k, v in x.items()} for r, x in packed.items()})
    print("DENSE", dense[0].get("bytes"), dense[0].get("keys"))
    assert packed[0]["kinds"] == ["32", "4", "4", "4"], packed[0]
    for rank in (0, 1):
        assert packed[rank]["live_state_unchanged"], packed[rank]
        assert packed[rank]["state_diff"] == [], packed[rank]
        assert packed[rank]["weights_exact"], packed[rank]
    assert "m_codes" in packed[0]["keys"] and "v_col" in packed[0]["keys"], packed[0]
    # Only the 32-bit bias keeps float32 moments.
    assert packed[0]["dense_entries"] == 1, packed[0]
    assert dense[0]["keys"] == ["exp_avg", "exp_avg_sq", "step"], dense[0]
    assert packed[0]["bytes"] * 2 < dense[0]["bytes"], (packed[0]["bytes"], dense[0]["bytes"])

    # Without column scales the packed state is per row only.
    nocol = _run(
        str(tmp_path / "nocol"),
        2,
        "save",
        {"CASE_NAME": "packed", "UNSLOTH_ADAMW_4BIT_COLUMNS": "0"},
    )
    for rank in (0, 1):
        assert nocol[rank]["state_diff"] == [] and nocol[rank]["weights_exact"], nocol[rank]
    assert "v_col" not in nocol[0]["keys"], nocol[0]

    # Another world size: the packed checkpoint decodes each row with the column scales of the shard that saved
    # it, so it resumes to the same state as the float32 checkpoint of the same run.
    one = _run(str(tmp_path), 1, "load")[0]
    assert one["kinds"].count("4") >= 3, one
    assert one["state_diff"] == [] and one["weights_exact"], one
