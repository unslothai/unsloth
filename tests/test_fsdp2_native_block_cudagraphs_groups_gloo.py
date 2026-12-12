# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_BLOCK_CUDAGRAPHS=1, native FSDP2 (gloo, world 2): the gathered-weight keep planner sees every
parameter group of a unit (per-parameter meshes from shard_placement_fn) and charges a shared state once."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

pytestmark = pytest.mark.xdist_group("test_fsdp2_native_block_cudagraphs_groups_gloo")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_block_cudagraphs_flex_gloo import (  # noqa: E402
    STEPS,
    _build,
    _load_block_compile,
    _mark_blocks,
)
from test_fsdp2_native_layout_agree_gloo import _init, _spawn  # noqa: E402
from test_fsdp2_native_units import _load_native  # noqa: E402


def _fsdp_common():
    try:
        from torch.distributed.fsdp._fully_shard import _fsdp_common
    except ImportError:
        return None
    return _fsdp_common if hasattr(_fsdp_common, "ShardPlacementResult") else None


def _block_params(model):
    """{block index: [(gather output storage sizes), ...]} over every group of every state."""
    native = sys.modules["unsloth.models.fsdp2_native"]
    index = {id(m): i for i, layer in enumerate(model.model.layers) for m in layer.modules()}
    sizes = {i: [] for i in range(len(model.model.layers))}
    for state in native._fsdp_states(model):
        for group in native._groups_of(state):
            for fsdp_param in group.fsdp_params:
                block = index.get(id(fsdp_param._module_info.module))
                if block is not None:
                    outs = getattr(fsdp_param, "all_gather_outputs", None) or []
                    sizes[block].append(sum(t.untyped_storage().size() for t in outs))
    return sizes


def _train(model, rank):
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr = 0.1)
    losses = []
    for step in range(STEPS):
        ids = torch.randint(
            3, 256, (2, 16), generator = torch.Generator().manual_seed(10 * rank + step)
        )
        loss = model(input_ids = ids, labels = ids, use_cache = False).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
        losses.append(float(loss.detach()))
    return losses


def _per_param_mesh(
    native,
    bc,
    rank,
    budget_blocks = None,
):
    """MLP weights on a second mesh over the same ranks: every decoder unit holds two parameter groups."""
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import Shard

    common = _fsdp_common()
    os.environ["UNSLOTH_BLOCK_CUDAGRAPHS"] = "1"
    bc._COMPILE_OPTIONS["triton.cudagraphs"] = True
    model = _build("sdpa")
    if budget_blocks is not None:
        block = sum(p.numel() * 4 for p in model.model.layers[0].parameters())
        os.environ["UNSLOTH_BLOCK_CUDAGRAPHS_FSDP2_KEEP_GB"] = str(block * budget_blocks / 2**30)
    mlp = {id(p) for layer in model.model.layers for p in layer.mlp.parameters()}
    # Same ranks, its own process group: FSDP2 groups parameters by process group.
    mesh = DeviceMesh.from_group(dist.new_group([0, 1]), "cpu")
    second = common.FSDPMeshInfo(mesh, shard_mesh_dim = 0)

    def placement(param):
        return common.ShardPlacementResult(Shard(0), second) if id(param) in mlp else None

    restore = _mark_blocks(model, bc)
    try:
        native.shard_model(
            model,
            native.FSDP2Config(
                param_dtype = torch.float32, fit_layout = False, shard_placement_fn = placement
            ),
        )
        groups = [len(native._groups_of(layer._get_fsdp_state())) for layer in model.model.layers]
        losses = _train(model, rank)
        return {
            "groups": groups,
            "losses": losses,
            "sizes": _block_params(model),
            "graphs_off": [
                bool(layer.__dict__.get("_unsloth_block_graphs_off"))
                for layer in model.model.layers
            ],
        }
    finally:
        for cls, original in restore.items():
            cls.forward = original
        os.environ.pop("UNSLOTH_BLOCK_CUDAGRAPHS_FSDP2_KEEP_GB", None)


def _shared_state(native, bc):
    """One fully_shard over both decoder layers (one state, two modules): bytes are charged once."""
    from torch.distributed.fsdp import fully_shard

    os.environ["UNSLOTH_BLOCK_CUDAGRAPHS"] = "1"
    bc._COMPILE_OPTIONS["triton.cudagraphs"] = True
    model = _build("sdpa")
    layers = list(model.model.layers)
    total = sum(p.numel() * 4 for layer in layers for p in layer.parameters())
    # Fits both layers once (1.5x), not twice.
    os.environ["UNSLOTH_BLOCK_CUDAGRAPHS_FSDP2_KEEP_GB"] = str(total * 1.5 / 2**30)
    restore = _mark_blocks(model, bc)
    try:
        fully_shard(layers)
        fully_shard(model)
        count = native._keep_unsharded_for_block_cudagraphs(model)
        held = [
            all(getattr(fp, "_unsloth_keep_unsharded", False) for fp in g.fsdp_params)
            for g in native._groups_of(layers[0]._get_fsdp_state())
        ]
        return {
            "count": count,
            "params": sum(1 for layer in layers for _ in layer.parameters()),
            "held": held,
            "graphs_off": [
                bool(layer.__dict__.get("_unsloth_block_graphs_off")) for layer in layers
            ],
        }
    finally:
        for cls, original in restore.items():
            cls.forward = original
        os.environ.pop("UNSLOTH_BLOCK_CUDAGRAPHS_FSDP2_KEEP_GB", None)


def _worker(rank, world, port, out, path):
    dist = _init(rank, world, port)
    try:
        native = _load_native()
        bc = _load_block_compile()
        res = {
            "multi": _per_param_mesh(native, bc, rank),
            # Budget for one block: the whole two-group block counts, so both stay over it.
            "multi_budget": _per_param_mesh(native, bc, rank, budget_blocks = 1.5),
            "shared": _shared_state(native, bc),
        }
        torch.save(res, f"{path}.rank{rank}")
        out.put("ok")
    except Exception as exc:
        import traceback
        out.put({"error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"})
    finally:
        os.environ.pop("UNSLOTH_BLOCK_CUDAGRAPHS", None)
        dist.destroy_process_group()


@pytest.fixture(scope = "module")
def ranks(tmp_path_factory):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Gemma3TextConfig"):
        pytest.skip(reason = "needs transformers with Gemma3TextConfig for the tiny model")
    if _fsdp_common() is None:
        pytest.skip(
            reason = "needs a torch whose FSDP2 has ShardPlacementResult (per-parameter meshes)"
        )
    path = str(tmp_path_factory.mktemp("cudagraphs_groups") / "res.pt")
    payloads = _spawn(_worker, path)
    assert payloads == ["ok", "ok"], payloads
    res = [torch.load(f"{path}.rank{r}") for r in range(2)]
    for r, run in enumerate(res):
        print("GROUPS_KEEP", r, run)
    return res


def test_every_group_of_a_multi_group_unit_keeps_its_weights(ranks):
    for res in ranks:
        run = res["multi"]
        assert all(n == 2 for n in run["groups"]), run
        for sizes in run["sizes"].values():
            assert sizes and all(size > 0 for size in sizes), run
        assert run["graphs_off"] == [False, False], run


def test_multi_group_blocks_are_charged_whole(ranks):
    for res in ranks:
        run = res["multi_budget"]
        assert run["graphs_off"] == [True, True], run
        for sizes in run["sizes"].values():
            assert sizes and all(size == 0 for size in sizes), run
        assert run["losses"] == res["multi"]["losses"]


def test_a_shared_state_is_charged_once(ranks):
    for res in ranks:
        run = res["shared"]
        assert run["count"] == run["params"], run
        assert run["held"] and all(run["held"]), run
        assert run["graphs_off"] == [False, False], run
