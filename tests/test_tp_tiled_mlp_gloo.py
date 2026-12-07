# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("UNSLOTH_ZOO_DISABLE_GPU_INIT", "1")

import functools  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_oracle import QWEN3, _batch, build, tpn  # noqa: E402

R = pytest.importorskip("unsloth_zoo.tiling_registry")
if not hasattr(R, "_tp_region"):
    pytest.skip("unsloth_zoo without tiling on tensor parallel regions", allow_module_level = True)

# tp = 4 needs head counts and intermediate size divisible by 4 (tiny Qwen3 has 4 query / 2 kv heads).
_QWEN3_TP4 = {"num_attention_heads": 8, "num_key_value_heads": 4, "intermediate_size": 64}
_TILES = "rows:3"


def _grads(model):
    return {
        n: tpn._full(p.grad, p).detach().clone()
        for n, p in model.named_parameters()
        if p.grad is not None
    }


def _mlps(model):
    return [m for n, m in model.named_modules() if n.endswith(".mlp")]


def _step(model, ids):
    model.zero_grad(set_to_none = True)
    out = model(input_ids = ids, labels = ids, use_cache = False)
    out.loss.backward()
    return float(out.loss), _grads(model)


def _counted(fn):
    calls = {"n": 0}
    real = tpn._all_reduce

    def counting(tensor, group):
        calls["n"] += 1
        return real(tensor, group)

    tpn._all_reduce = counting
    try:
        return fn(), calls["n"]
    finally:
        tpn._all_reduce = real


def _case_parity(
    rank,
    world,
    tmp,
    order,
    overrides,
    dropout,
    mlp_dropout = False,
):
    from torch.distributed.device_mesh import init_device_mesh

    kw = {"lora_dropout": dropout} if dropout else {}
    ref = build(QWEN3, overrides, **kw)
    plain = build(QWEN3, overrides, **kw)
    tiled = build(QWEN3, overrides, **kw)
    ids = _batch(ref)
    if mlp_dropout:
        # Unused extra_dropout still wraps the region in a dropout mode, which must cover every tile and recompute.
        for m in (ref, plain, tiled):
            for mlp in _mlps(m):
                mlp.extra_dropout = torch.nn.Dropout(0.1)
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    if dropout:
        # Tiles draw their own dropout masks, so the dropout reference is tiled too.
        assert R.install(ref, _TILES, verbose = False).tiled
    if order == "before":
        assert R.install(tiled, _TILES, verbose = False).tiled
    tpn.apply_tensor_parallel(plain, mesh["tp"])
    tpn.apply_tensor_parallel(tiled, mesh["tp"])
    if order == "after":
        R.install(tiled, _TILES, verbose = False)
    else:
        R.revalidate(tiled, verbose = False)
    n_mlp = len(_mlps(tiled))
    assert n_mlp and all(R.is_tiled(m) for m in _mlps(tiled)), R.tiled_modules(tiled)
    assert not any(R.is_tiled(m) for m in _mlps(plain))
    for m in (ref, plain, tiled):
        m.train(bool(dropout or mlp_dropout))

    tile_calls = []
    mlp0 = _mlps(tiled)[0]
    inner = mlp0.__dict__["_unsloth_forward"]
    bound = R._bind(mlp0, inner)
    # A partial, not a plain function: the registry calls it with the tile only, like `inner`.
    mlp0.__dict__["_unsloth_forward"] = functools.partial(
        lambda *a, **k: tile_calls.append(1) or bound(*a, **k)
    )

    torch.manual_seed(7)
    want = _step(ref, ids)
    torch.manual_seed(7)
    (plain_out, plain_calls) = _counted(lambda: _step(plain, ids))
    modes = []
    real_state = tpn._DropoutState

    class _CountedState(real_state):
        def __init__(self, module):
            modes.append(module is mlp0)
            super().__init__(module)

    tpn._DropoutState = _CountedState
    torch.manual_seed(7)
    try:
        (tiled_out, tiled_calls) = _counted(lambda: _step(tiled, ids))
    finally:
        tpn._DropoutState = real_state
    mlp0.__dict__["_unsloth_forward"] = inner
    return {
        "want": want,
        "plain": plain_out,
        "tiled": tiled_out,
        "plain_calls": plain_calls,
        "tiled_calls": tiled_calls,
        "tiles": len(tile_calls),
        "mlp0_modes": sum(modes),
        "n_mlp": n_mlp,
    }


def _case_skip(rank, world, tmp):
    from torch.distributed.device_mesh import init_device_mesh

    model = build(QWEN3, {})
    mesh = init_device_mesh("cpu", (world,), mesh_dim_names = ("tp",))
    tpn.apply_tensor_parallel(model, mesh["tp"])
    os.environ["UNSLOTH_TILED_MLP_TP"] = "0"
    try:
        report = R.install(model, _TILES, verbose = False)
    finally:
        os.environ.pop("UNSLOTH_TILED_MLP_TP", None)
    reasons = sorted({r for _, _, r in report.skipped if r.startswith("tensor parallel")})
    on = R.install(model, _TILES, verbose = False)
    return {"off_tiled": len(report.tiled), "reasons": reasons, "on_tiled": len(on.tiled)}


CASES = {"parity": _case_parity, "skip": _case_skip}


def _worker(rank, world, port, case, tmp, kwargs):
    os.environ.update(
        MASTER_ADDR = "127.0.0.1",
        MASTER_PORT = str(port),
        RANK = str(rank),
        WORLD_SIZE = str(world),
        LOCAL_RANK = str(rank),
        LOCAL_WORLD_SIZE = str(world),
    )
    import datetime

    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank = rank, world_size = world, timeout = datetime.timedelta(seconds = 120)
    )
    finished = False
    try:
        res = CASES[case](rank, world, tmp, **kwargs)
        torch.save(res, os.path.join(tmp, f"result_{rank}.pt"))
        finished = True
    finally:
        dist.destroy_process_group()
    if finished:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def _spawn(case, world, **kwargs):
    from tests._rendezvous_port import free_port

    ctx = multiprocessing.get_context("spawn")
    port = free_port()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(target = _worker, args = (r, world, port, case, tmp, kwargs))
            for r in range(world)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(600)
        codes = [p.exitcode for p in procs]
        assert codes == [0] * world, f"rank exit codes {codes}"
        return [
            torch.load(os.path.join(tmp, f"result_{r}.pt"), weights_only = False)
            for r in range(world)
        ]


@pytest.mark.parametrize("dropout", [0.0, 0.1, "mlp"])
@pytest.mark.parametrize("order", ["before", "after"])
@pytest.mark.parametrize("world", [2, 4])
def test_tiled_mlp_on_tp_regions_matches_untiled_and_one_process(world, order, dropout):
    if dropout and world == 4:
        pytest.skip("dropout parity is covered at tp = 2")
    mlp_dropout = dropout == "mlp"
    dropout = 0.0 if mlp_dropout else dropout
    results = _spawn(
        "parity",
        world,
        order = order,
        overrides = _QWEN3_TP4 if world == 4 else {},
        dropout = dropout,
        mlp_dropout = mlp_dropout,
    )
    for res in results:
        if mlp_dropout:
            assert res["mlp0_modes"] == res["tiles"], (res["mlp0_modes"], res["tiles"])
        # 5 tiles, run again in the backward recompute: >= 10 means the tile loop really ran.
        assert res["tiles"] >= 10, res["tiles"]
        assert res["tiled_calls"] == res["plain_calls"], (res["tiled_calls"], res["plain_calls"])
        plain_loss, plain_grads = res["plain"]
        tiled_loss, tiled_grads = res["tiled"]
        want_loss, want_grads = res["want"]
        assert tiled_grads.keys() == plain_grads.keys() == want_grads.keys()
        assert abs(tiled_loss - want_loss) < 1e-5, (tiled_loss, want_loss)
        if not dropout:
            assert abs(tiled_loss - plain_loss) < 1e-5, (tiled_loss, plain_loss)
        for name, g in tiled_grads.items():
            torch.testing.assert_close(g, want_grads[name], rtol = 1e-4, atol = 1e-5, msg = name)
            if not dropout:
                torch.testing.assert_close(g, plain_grads[name], rtol = 1e-5, atol = 1e-6, msg = name)
    assert len({round(r["tiled"][0], 6) for r in results}) == 1


def test_kill_switch_keeps_tp_regions_untiled():
    for res in _spawn("skip", 2):
        assert res["off_tiled"] == 0 and res["reasons"], res
        assert res["on_tiled"] > 0, res


def test_source_check_reads_the_tiled_mlps_own_forward():
    """Source check reads the per-tile forward, not zoo's wrapper: its math.prod(lead) reads as a reduction."""
    model = build(QWEN3, {})
    assert R.install(model, _TILES, verbose = False).tiled
    mlps = _mlps(model)
    assert mlps and all(R.is_tiled(m) for m in mlps)
    for i, mlp in enumerate(mlps):
        tpn._check_mlp_source(mlp, f"model.layers.{i}.mlp")
