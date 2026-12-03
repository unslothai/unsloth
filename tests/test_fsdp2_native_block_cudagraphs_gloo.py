# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_BLOCK_CUDAGRAPHS=1 under native FSDP2 (gloo, world 2): gathered weights keep one address across
steps so block CUDA graphs replay, and losses still match the run without graphs bitwise."""

import multiprocessing
import os

if multiprocessing.parent_process() is not None or getattr(
    multiprocessing.current_process(), "_inheriting", False
):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # spawned gloo ranks: CPU only, also on GPU hosts

import sys  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

pytestmark = pytest.mark.xdist_group("test_fsdp2_native_block_cudagraphs_gloo")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_fsdp2_native_layout_agree_gloo import REPO_ID, _init, _spawn  # noqa: E402
from test_fsdp2_native_units import _build, _load_native  # noqa: E402

STEPS = 3


def _gathered(model):
    """(inside a decoder block, storage size, storage address) per all-gather output."""
    from torch.distributed.fsdp import FSDPModule

    in_block = {id(m) for layer in model.modules() if _is_block(layer) for m in layer.modules()}
    out = []
    for module in model.modules():
        if not isinstance(module, FSDPModule):
            continue
        group = getattr(module._get_fsdp_state(), "_fsdp_param_group", None)
        for fsdp_param in getattr(group, "fsdp_params", None) or ():
            block = id(fsdp_param._module_info.module) in in_block
            for t in getattr(fsdp_param, "all_gather_outputs", None) or []:
                out.append((block, t.untyped_storage().size(), t.untyped_storage().data_ptr()))
    return out


def _is_block(module):
    return type(module).__name__.endswith("DecoderLayer")


def _mark_blocks(model):
    """Stand in for _block_compile, which wraps each decoder block class forward (CUDA only)."""
    restore = {}
    for module in model.modules():
        cls = type(module)
        if _is_block(module) and cls not in restore:
            original = cls.forward

            def forward(
                self,
                *args,
                _original = original,
                **kwargs,
            ):
                return _original(self, *args, **kwargs)

            forward._unsloth_block_compiled = True
            restore[cls] = original
            cls.forward = forward
    return restore


def _run(
    native,
    layout,
    graphs,
    blocks = True,
):
    os.environ["UNSLOTH_BLOCK_CUDAGRAPHS"] = "1" if graphs else "0"
    rank = int(os.environ["RANK"])
    torch.manual_seed(0)
    model = _build(REPO_ID, "AutoModelForCausalLM")
    restore = _mark_blocks(model) if blocks else {}
    try:
        return _train(native, model, layout, rank)
    finally:
        for cls, original in restore.items():
            cls.forward = original


def _train(native, model, layout, rank):
    if layout == "lora":
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(r = 4, lora_alpha = 8, target_modules = "all-linear"))
        g = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.copy_(torch.randn(p.shape, generator = g) * 0.02)
        cfg = native.FSDP2Config(param_dtype = torch.float32, fit_layout = True)
    else:
        cfg = native.FSDP2Config(param_dtype = torch.float32, fit_layout = False)
    native.shard_model(model, cfg)
    model.train()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr = 0.5)
    losses, gathered = [], []
    for step in range(STEPS):
        ids = torch.randint(
            3, 1000, (2, 16), generator = torch.Generator().manual_seed(100 * rank + step)
        )
        loss = model(input_ids = ids, labels = ids, use_cache = False).loss
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none = True)
        losses.append(float(loss.detach()))
        gathered.append(_gathered(model))
    graphs_off = sum(bool(m.__dict__.get("_unsloth_block_graphs_off")) for m in model.modules())
    return {"losses": losses, "gathered": gathered, "graphs_off_blocks": graphs_off}


def _graphs_off_with_bf16_gather(native):
    """float32 weights gathered in bfloat16, under a budget only their bfloat16 size fits: each
    block's _unsloth_block_graphs_off right after sharding (before FSDP2's lazy init)."""
    os.environ["UNSLOTH_BLOCK_CUDAGRAPHS"] = "1"
    torch.manual_seed(0)
    model = _build(REPO_ID, "AutoModelForCausalLM")
    restore = _mark_blocks(model)
    fp32 = sum(p.numel() * 4 for m in model.modules() if _is_block(m) for p in m.parameters())
    os.environ["UNSLOTH_BLOCK_CUDAGRAPHS_FSDP2_KEEP_GB"] = str(0.75 * fp32 / 2**30)
    try:
        native.shard_model(
            model, native.FSDP2Config(param_dtype = torch.bfloat16, fit_layout = False)
        )
        return [
            m.__dict__.get("_unsloth_block_graphs_off") for m in model.modules() if _is_block(m)
        ]
    finally:
        os.environ.pop("UNSLOTH_BLOCK_CUDAGRAPHS_FSDP2_KEEP_GB", None)
        for cls, original in restore.items():
            cls.forward = original


def _worker(rank, world, port, out, path):
    dist = _init(rank, world, port)
    try:
        native = _load_native()
        res = {
            (layout, graphs): _run(native, layout, graphs)
            for layout in ("lora", "full")
            for graphs in (False, True)
        }
        res["full", "no_blocks"] = _run(native, "full", True, blocks = False)
        os.environ["UNSLOTH_BLOCK_CUDAGRAPHS_FSDP2_KEEP_GB"] = "0"
        try:
            res["full", "over_budget"] = _run(native, "full", True)
        finally:
            os.environ.pop("UNSLOTH_BLOCK_CUDAGRAPHS_FSDP2_KEEP_GB", None)
        res["full", "bf16_gather"] = _graphs_off_with_bf16_gather(native)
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
    pytest.importorskip("transformers")
    pytest.importorskip("peft")
    path = str(tmp_path_factory.mktemp("cudagraphs") / "res.pt")
    payloads = _spawn(_worker, path)
    assert payloads == ["ok", "ok"], payloads
    return [torch.load(f"{path}.rank{r}") for r in range(2)]


@pytest.mark.parametrize("layout", ["lora", "full"])
def test_gathered_weights_keep_one_address_under_block_cudagraphs(ranks, layout):
    for res in ranks:
        steps = [[g for g in snap if g[0]] for snap in res[layout, True]["gathered"]]
        assert steps[0], "no FSDP-managed block parameters found"
        for snap in steps:
            assert all(size > 0 for _, size, _ in snap), snap
        assert all(snap == steps[0] for snap in steps), steps


def test_weights_outside_blocks_are_still_freed(ranks):
    # Embeddings, head and final norm never enter a block graph: keeping them would only cost memory.
    for res in ranks:
        outside = [g for g in res["full", True]["gathered"][-1] if not g[0]]
        assert outside and all(size == 0 for _, size, _ in outside), outside


def test_nothing_is_kept_without_compiled_blocks(ranks):
    for res in ranks:
        snap = res["full", "no_blocks"]["gathered"][-1]
        assert any(size == 0 for _, size, _ in snap), snap
        assert res["full", "no_blocks"]["losses"] == res["full", False]["losses"]


@pytest.mark.parametrize("layout", ["lora", "full"])
def test_kept_weights_follow_the_optimizer(ranks, layout):
    for res in ranks:
        assert res[layout, True]["losses"] == res[layout, False]["losses"]
        assert len(set(res[layout, True]["losses"])) == STEPS  # the weights did move


@pytest.mark.parametrize("layout", ["lora", "full"])
def test_without_graphs_the_gathered_weights_are_freed(ranks, layout):
    for res in ranks:
        snap = res[layout, False]["gathered"][-1]
        assert any(size == 0 for _, size, _ in snap), snap


def test_over_the_keep_budget_nothing_is_kept_and_those_blocks_skip_graphs(ranks):
    """A sharded full finetune kept every block weight gathered in fp32 (T4 Qwen3-0.6B: 1.64 GiB
    per rank) for graphs that measured no faster: over the budget keep nothing, run no graphs."""
    for res in ranks:
        run = res["full", "over_budget"]
        blocks = [g for g in run["gathered"][-1] if g[0]]
        assert blocks and any(size == 0 for _, size, _ in blocks), blocks
        assert run["graphs_off_blocks"] > 0
        assert run["losses"] == res["full", False]["losses"]


@pytest.mark.parametrize("layout", ["lora", "full"])
def test_within_the_keep_budget_blocks_keep_their_graphs(ranks, layout):
    for res in ranks:
        assert res[layout, True]["graphs_off_blocks"] == 0


def test_the_keep_budget_counts_weights_in_the_gather_dtype(ranks):
    """torch 2.15 keeps the MixedPrecisionPolicy on each FSDPParam only, not on the group."""
    for res in ranks:
        off = res["full", "bf16_gather"]
        assert off and not any(off), off
